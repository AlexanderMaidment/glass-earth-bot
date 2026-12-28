"""
The coverage alert of glass-earth-bot: once a day, on GitHub Actions, it names
every question in the bot's tournaments that has no forecast from us when it
should have one, so that a missed question is seen the next morning instead
of at scoring time.

.github/workflows/coverage_alert.yaml runs it daily from the top of the
repository, only while the repository variable GLASS_EARTH_COVERAGE_ALERT is
true:

    uv run --locked python scripts/coverage_alert.py

What it checks, in the tournaments the bot's tournament mode forecasts
(main.py: FutureEval, MiniBench, and Market Pulse while GLASS_EARTH_MARKET_PULSE
is true):
1. Alex's rule: an open question that still has no forecast from us 24 hours
   (ALERT_AFTER_HOURS) after it opened.
2. A question that closed in the last 36 hours (MISSED_LOOKBACK_HOURS: a day,
   plus room for GitHub starting a daily schedule hours late) with no forecast
   from us. FutureEval and MiniBench questions are open for about 3 hours, so
   rule 1 alone would never see them.
"Ours" means Metaculus lists a forecast of ours on the question (the same test
as the bot's own already-forecast check) or forecasts/ledger.jsonl has a line
for it. Annulled and ambiguous questions are left out.

How it alerts: the bot's existing path (credit.py). Each question gets a
GitHub Actions error line and a line on the run's summary page, and the run
ends with a failing exit code, so GitHub emails the owner. A check that could
not read Metaculus fails the same way, so a broken alert is seen too.

Watch mode (--watch): the watchdog on forecasts accepted (watchdog.py). It
reads only the open questions, and names each one that opened 60 minutes or
more ago (WATCHDOG_MINUTES) with no forecast from us, with the same failing
exit code. It is for a scheduler that runs it every 20 minutes or so, from
GitHub or from outside it, so that a missing forecast is seen while the
question is still open, even when no forecast run starts at all. One GET per
tournament (more only past 100 open posts).

Comment sweep (--comments, L5): a comment under each forecast is a condition
of any prize. Every post that holds a forecast of ours made in the last 36
hours (MISSED_LOOKBACK_HOURS) must hold our private comments, one per
question of ours in it; each post short of that is named by ID and link with
the same failing exit code. A forecast made in the last 60 minutes
(COMMENT_GRACE_MINUTES) is left for the next sweep: a comment that failed is
tried again at the end of its run. One more GET per post checked, of the
listing the read-back reads (comments.py), which has not been checked against
the live site: a listing of another shape stops the sweep with an error, and
the workflow runs the sweep only while the repository variable
GLASS_EARTH_COMMENT_SWEEP is true.

It reads Metaculus with GETs only, with the bot's METACULUS_TOKEN, one at a
time, PAUSE_SECONDS apart, never retried: the first 429, refusal, error or
page that is not JSON stops it. It never forecasts, posts, comments or spends,
and it changes no file in the repository. Metaculus's terms of use do not
allow republishing its site material, so questions are named by their ID and
link only, never by their title or text.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import requests  # noqa: E402
from forecasting_tools import MetaculusClient  # noqa: E402

from comments import (  # noqa: E402
    COMMENTS_LIMIT,
    OWN_USER_PATH,
    comment_count,
    comments_listing_params,
    own_user_id,
)
from ledger import LEDGER_PATH, ForecastLedger  # noqa: E402
from season import MARKET_PULSE_ENV, market_pulse_on, season_from_env  # noqa: E402,F401
from watchdog import WATCHDOG_MINUTES, WatchedQuestion, overdue  # noqa: E402

API_BASE = "https://www.metaculus.com/api"
PAUSE_SECONDS = 4.0
REQUEST_TIMEOUT_SECONDS = 30
PAGE_SIZE = 100
MAX_PAGES = 20
ALERT_AFTER_HOURS = 24
MISSED_LOOKBACK_HOURS = 36
NOT_SCORED = ("annulled", "ambiguous")
# The comment sweep leaves a forecast this recent for the next sweep: its
# comment may still be on its way (a failed one is tried at the end of the run).
COMMENT_GRACE_MINUTES = 60


class CheckStopped(RuntimeError):
    """Metaculus could not be read. The message never holds the token or a reply."""


def tournaments(environ: Mapping[str, str]) -> list[tuple[str, int | str]]:
    """
    The tournaments the bot's tournament mode forecasts, as (name, id or
    slug): the same season settings main.py reads (season.py), so the alert
    follows the bot into a new season. Market Pulse joins only while its
    switch is true.
    """
    return season_from_env(environ).targets(market_pulse_on(environ))


class MetaculusReader:
    """Read-only GETs to the Metaculus API, one at a time with a pause, never retried."""

    def __init__(
        self,
        token: str,
        *,
        get: Callable[..., Any] = requests.get,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        self._token = token
        self._get = get
        self._pause = pause
        self.requests_made = 0
        # Our own user ID, read once, the first time a comments listing is asked for.
        self._own_id: int | None = None

    def _read(self, path: str, params: dict[str, Any] | None) -> Any:
        if self.requests_made:
            self._pause(PAUSE_SECONDS)
        self.requests_made += 1
        try:
            response = self._get(
                f"{API_BASE}/{path}",
                params=params,
                headers={"Authorization": f"Token {self._token}", "Accept-Language": "en"},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.RequestException as error:
            raise CheckStopped(f"a request failed ({type(error).__name__})") from None
        status = response.status_code
        if status == 429:
            raise CheckStopped("Metaculus answered 429 (too many requests)")
        if status in (401, 403):
            raise CheckStopped(f"Metaculus refused the request (HTTP {status})")
        if status != 200:
            raise CheckStopped(f"Metaculus answered HTTP {status}")
        try:
            return response.json()
        except ValueError:
            raise CheckStopped("Metaculus answered with a page that is not JSON, possibly an anti-bot check") from None

    def _page(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        body = self._read("posts/", params)
        results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(results, list):
            raise CheckStopped("Metaculus answered without a list of posts")
        return [p for p in results if isinstance(p, dict)]

    def posts(self, tournament: int | str, statuses: list[str]) -> list[dict[str, Any]]:
        """Every post in the tournament with one of the statuses: all pages, not only the first."""
        found: list[dict[str, Any]] = []
        for page in range(MAX_PAGES):
            batch = self._page(
                {
                    "tournaments": [tournament],
                    "statuses": statuses,
                    "limit": PAGE_SIZE,
                    "offset": page * PAGE_SIZE,
                    "order_by": "-published_time",
                    "with_cp": "false",
                }
            )
            found += batch
            if len(batch) < PAGE_SIZE:
                return found
        raise CheckStopped(f"more than {MAX_PAGES * PAGE_SIZE} posts in one listing, so it is incomplete")

    def comments(self, post_id: int) -> Any:
        """Our private comments on one post, as the read-back lists them (comments.py)."""
        if self._own_id is None:
            self._own_id = own_user_id(self._read(OWN_USER_PATH.lstrip("/"), None))
            if self._own_id is None:
                raise CheckStopped("our own user ID did not come back")
        return self._read("comments/", comments_listing_params(post_id, self._own_id))


def questions_in_post(post: dict[str, Any]) -> list[dict[str, Any]]:
    """The questions of a post the bot forecasts: a single one, a group's, or a conditional's two."""
    found: list[dict[str, Any]] = []
    if isinstance(post.get("question"), dict):
        found.append(post["question"])
    group = post.get("group_of_questions")
    if isinstance(group, dict):
        found += [q for q in group.get("questions") or [] if isinstance(q, dict)]
    conditional = post.get("conditional")
    if isinstance(conditional, dict):
        found += [conditional[k] for k in ("question_yes", "question_no") if isinstance(conditional.get(k), dict)]
    return found


def parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def utc_text(moment: datetime | None) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if moment else "Unknown"


def forecast_on_metaculus(question: dict[str, Any]) -> bool:
    """The bot's own test (forecasting_tools' already_forecasted): our forecast history is not empty."""
    mine = question.get("my_forecasts")
    history = mine.get("history") if isinstance(mine, dict) else None
    return bool(history)


@dataclass(frozen=True)
class Gap:
    kind: str  # "open" (rule 1) or "missed" (rule 2)
    tournament: str
    question_id: int
    post_id: int
    opened: datetime | None
    closed: datetime | None

    @property
    def url(self) -> str:
        return f"https://www.metaculus.com/questions/{self.post_id}/"

    def line(self, now: datetime) -> str:
        if self.kind == "open":
            hours = (now - self.opened).total_seconds() / 3600 if self.opened else 0
            return (
                f"{self.tournament}: question {self.question_id} ({self.url}) opened {utc_text(self.opened)} "
                f"and still has no forecast from us after {hours:.0f} hours"
            )
        return (
            f"{self.tournament}: question {self.question_id} ({self.url}) opened {utc_text(self.opened)}, "
            f"closed {utc_text(self.closed)} with no forecast from us"
        )


def find_gaps(
    name: str,
    open_posts: list[dict[str, Any]],
    closed_posts: list[dict[str, Any]],
    ours: set[int],
    now: datetime,
) -> tuple[list[Gap], int]:
    """The gaps in one tournament, and how many open questions were checked."""
    gaps: list[Gap] = []
    checked = 0
    for post in open_posts:
        for q in questions_in_post(post):
            if q.get("status") != "open" or not isinstance(q.get("id"), int):
                continue
            checked += 1
            opened = parse_time(q.get("open_time"))
            if opened is None or now - opened < timedelta(hours=ALERT_AFTER_HOURS):
                continue
            if forecast_on_metaculus(q) or q["id"] in ours:
                continue
            gaps.append(Gap("open", name, q["id"], post.get("id"), opened, None))
    for post in closed_posts:
        for q in questions_in_post(post):
            if q.get("status") not in ("closed", "resolved") or not isinstance(q.get("id"), int):
                continue
            if str(q.get("resolution") or "").lower() in NOT_SCORED:
                continue
            closed = parse_time(q.get("actual_close_time")) or parse_time(q.get("scheduled_close_time"))
            opened = parse_time(q.get("open_time"))
            if closed is None or opened is None or not (now - timedelta(hours=MISSED_LOOKBACK_HOURS) <= closed <= now):
                continue
            if forecast_on_metaculus(q) or q["id"] in ours:
                continue
            gaps.append(Gap("missed", name, q["id"], post.get("id"), opened, closed))
    return gaps, checked


def _moment(value: Any) -> datetime | None:
    """A time as the API gives it: ISO text, or seconds since 1970."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    return parse_time(value)


def latest_forecast_time(question: dict[str, Any], recorded: Mapping[int, datetime]) -> datetime | None:
    """When our latest forecast on a question was made: the ledger's time or Metaculus's, the later."""
    times = [recorded[question["id"]]] if question.get("id") in recorded else []
    mine = question.get("my_forecasts")
    history = mine.get("history") if isinstance(mine, dict) else None
    for entry in history if isinstance(history, list) else []:
        moment = _moment(entry.get("start_time")) if isinstance(entry, dict) else None
        if moment is not None:
            times.append(moment)
    return max(times) if times else None


@dataclass(frozen=True)
class CommentCheck:
    """A post with a recent forecast of ours, and the questions in it that hold one."""

    tournament: str
    post_id: int
    question_ids: tuple[int, ...]

    @property
    def url(self) -> str:
        return f"https://www.metaculus.com/questions/{self.post_id}/"


def posts_to_sweep(
    name: str,
    posts: list[dict[str, Any]],
    ours: set[int],
    recorded: Mapping[int, datetime],
    now: datetime,
) -> list[CommentCheck]:
    """
    The posts the comment sweep reads: each with a forecast of ours made
    between MISSED_LOOKBACK_HOURS and COMMENT_GRACE_MINUTES ago. When the time
    of a forecast cannot be told, its question counts if it is open or closed
    in the last MISSED_LOOKBACK_HOURS. Annulled and ambiguous questions are
    left out.
    """
    oldest = now - timedelta(hours=MISSED_LOOKBACK_HOURS)
    newest = now - timedelta(minutes=COMMENT_GRACE_MINUTES)
    found: list[CommentCheck] = []
    for post in posts:
        if not isinstance(post.get("id"), int):
            continue
        with_ours: list[int] = []
        due = False
        for q in questions_in_post(post):
            if not isinstance(q.get("id"), int) or str(q.get("resolution") or "").lower() in NOT_SCORED:
                continue
            if not (forecast_on_metaculus(q) or q["id"] in ours):
                continue
            with_ours.append(q["id"])
            made = latest_forecast_time(q, recorded)
            if made is not None:
                due = due or oldest <= made <= newest
                continue
            closed = parse_time(q.get("actual_close_time")) or parse_time(q.get("scheduled_close_time"))
            due = due or q.get("status") == "open" or (closed is not None and oldest <= closed <= now)
        if due:
            found.append(CommentCheck(name, post["id"], tuple(with_ours)))
    return found


def watched_questions(open_posts: list[dict[str, Any]], ours: set[int]) -> list[WatchedQuestion]:
    """The open questions of these posts as the watchdog sees them (watchdog.py)."""
    found: list[WatchedQuestion] = []
    for post in open_posts:
        for q in questions_in_post(post):
            if q.get("status") != "open" or not isinstance(q.get("id"), int):
                continue
            post_id = post.get("id") if isinstance(post.get("id"), int) else None
            found.append(
                WatchedQuestion(
                    question_id=q["id"],
                    post_id=post_id,
                    url=f"https://www.metaculus.com/questions/{post_id}/" if post_id else None,
                    opened=parse_time(q.get("open_time")),
                    ours=forecast_on_metaculus(q) or q["id"] in ours,
                )
            )
    return found


def _workflow_text(text: str) -> str:
    # GitHub's escaping for the message of a workflow command (as in credit.py).
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _summary(step_summary: str | None, lines: list[str]) -> None:
    if not step_summary:
        return
    try:
        with open(step_summary, "a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n\n")
    except OSError as error:
        print(f"Could not write to the run's summary page: {type(error).__name__}")


def run(
    *,
    now: datetime | None = None,
    environ: Mapping[str, str] | None = None,
    get: Callable[..., Any] = requests.get,
    pause: Callable[[float], None] = time.sleep,
    ledger_path: Path = LEDGER_PATH,
    step_summary: str | None = None,
    watch_minutes: int | None = None,
    comment_sweep: bool = False,
) -> int:
    """
    One check. Returns the exit code: 0 with no gap, 1 with a gap or when the
    check failed. With watch_minutes, the watchdog only (open questions).
    With comment_sweep, the comment sweep only (L5).
    """
    environ = os.environ if environ is None else environ
    now = now if now is not None else datetime.now(timezone.utc)
    token = (environ.get("METACULUS_TOKEN") or "").strip()
    if not token:
        message = "METACULUS_TOKEN is not set, so Metaculus was not asked. Nothing was checked."
        print(f"::error title=Coverage check failed::{_workflow_text(message)}")
        _summary(step_summary, [f"**Coverage check failed.** {message}"])
        return 1
    try:
        targets = tournaments(environ)
    except ValueError as error:  # a season setting the bot cannot use (season.py)
        message = f"{error} Metaculus was not asked. Nothing was checked."
        print(f"::error title=Coverage check failed::{_workflow_text(message)}")
        _summary(step_summary, [f"**Coverage check failed.** {message}"])
        return 1
    ledger = ForecastLedger(Path(ledger_path))
    ours = ledger.question_ids()
    reader = MetaculusReader(token, get=get, pause=pause)
    if comment_sweep:
        return _sweep(reader, targets, ours, ledger.last_recorded_at(), now, step_summary)
    if watch_minutes is not None:
        return _watch(reader, targets, ours, now, watch_minutes, step_summary)
    gaps: list[Gap] = []
    checked: dict[str, int] = {}
    try:
        for name, tournament in targets:
            open_posts = reader.posts(tournament, ["open"])
            closed_posts = reader.posts(tournament, ["closed", "resolved"])
            found, count = find_gaps(name, open_posts, closed_posts, ours, now)
            gaps += found
            checked[f"{name} ({tournament})"] = count
    except CheckStopped as stop:
        message = f"Could not read Metaculus: {stop}. Nothing was checked; nothing is retried."
        print(f"::error title=Coverage check failed::{_workflow_text(message)}")
        _summary(step_summary, [f"**Coverage check failed.** {message}"])
        return 1
    where = ", ".join(f"{k}: {v} open" for k, v in checked.items())
    if not gaps:
        print(
            f"Coverage OK at {utc_text(now)}. {where}. Every open question has our forecast or opened under "
            f"{ALERT_AFTER_HOURS} hours ago, and none closed without one in the last {MISSED_LOOKBACK_HOURS} hours."
        )
        return 0
    late = [g for g in gaps if g.kind == "open"]
    missed = [g for g in gaps if g.kind == "missed"]
    for gap in gaps:
        print(f"::error title=Coverage gap::{_workflow_text(gap.line(now))}")
    lines = [f"**Coverage gap at {utc_text(now)}.** {where}."]
    if late:
        lines += ["", f"Open {ALERT_AFTER_HOURS} hours or more with no forecast from us ({len(late)}):", ""]
        lines += [f"- {g.line(now)}" for g in late]
    if missed:
        lines += ["", f"Closed in the last {MISSED_LOOKBACK_HOURS} hours with no forecast from us ({len(missed)}):", ""]
        lines += [f"- {g.line(now)}" for g in missed]
    _summary(step_summary, lines)
    print(
        f"Coverage: {len(late)} open question(s) without our forecast {ALERT_AFTER_HOURS} hours after opening, "
        f"{len(missed)} closed in the last {MISSED_LOOKBACK_HOURS} hours without one. {where}."
    )
    return 1


def _watch(
    reader: MetaculusReader,
    targets: list[tuple[str, int | str]],
    ours: set[int],
    now: datetime,
    minutes: int,
    step_summary: str | None,
) -> int:
    """The watchdog on forecasts accepted, on the open questions only. Exit code as run()."""
    late: list[tuple[str, Any]] = []
    checked: dict[str, int] = {}
    try:
        for name, tournament in targets:
            watched = watched_questions(reader.posts(tournament, ["open"]), ours)
            checked[f"{name} ({tournament})"] = len(watched)
            late += [(name, item) for item in overdue(watched, now, minutes)]
    except CheckStopped as stop:
        message = f"Could not read Metaculus: {stop}. Nothing was checked; nothing is retried."
        print(f"::error title=Watchdog failed::{_workflow_text(message)}")
        _summary(step_summary, [f"**Watchdog failed.** {message}"])
        return 1
    where = ", ".join(f"{k}: {v} open" for k, v in checked.items())
    if not late:
        print(f"Watchdog OK at {utc_text(now)}. {where}. No open question has gone {minutes} minutes without our forecast.")
        return 0
    lines = [f"**Watchdog at {utc_text(now)}.** {where}.", ""]
    for name, item in late:
        q = item.question
        line = (
            f"{name}: question {q.question_id} ({q.url}) opened {utc_text(q.opened)} and has had no forecast "
            f"from us for {item.minutes_open} minutes"
        )
        print(f"::error title=Forecast overdue::{_workflow_text(line)}")
        lines.append(f"- {line}")
    _summary(step_summary, lines)
    print(f"Watchdog: {len(late)} open question(s) without our forecast {minutes} minutes or more after opening. {where}.")
    return 1


def _sweep(
    reader: MetaculusReader,
    targets: list[tuple[str, int | str]],
    ours: set[int],
    recorded: Mapping[int, datetime],
    now: datetime,
    step_summary: str | None,
) -> int:
    """The comment sweep (L5): each post with a recent forecast of ours holds our comments. Exit code as run()."""
    short: list[tuple[CommentCheck, int]] = []
    checked = 0
    try:
        for name, tournament in targets:
            posts = reader.posts(tournament, ["open"]) + reader.posts(tournament, ["closed", "resolved"])
            for check in posts_to_sweep(name, posts, ours, recorded, now):
                count = comment_count(reader.comments(check.post_id), check.post_id)
                if count is None:
                    raise CheckStopped(
                        f"the comments listing of post {check.post_id} is not in the shape expected, "
                        "so no comment could be counted"
                    )
                checked += 1
                if count < min(len(check.question_ids), COMMENTS_LIMIT):
                    short.append((check, count))
    except CheckStopped as stop:
        message = f"Could not read Metaculus: {stop}. The sweep stopped there; nothing is retried."
        print(f"::error title=Comment sweep failed::{_workflow_text(message)}")
        _summary(step_summary, [f"**Comment sweep failed.** {message}"])
        return 1
    if not short:
        print(
            f"Comments OK at {utc_text(now)}. {checked} post(s) with a forecast of ours from the last "
            f"{MISSED_LOOKBACK_HOURS} hours checked; each holds our private comment, one per question."
        )
        return 0
    lines = [f"**Forecasts without a comment at {utc_text(now)}.** {checked} post(s) checked.", ""]
    for check, count in short:
        ids = ", ".join(str(i) for i in check.question_ids)
        line = (
            f"{check.tournament}: post {check.post_id} ({check.url}) holds a forecast of ours on "
            f"{len(check.question_ids)} question(s) ({ids}) and {count} comment(s) of ours"
        )
        print(f"::error title=Forecast without comment::{_workflow_text(line)}")
        lines.append(f"- {line}")
    _summary(step_summary, lines)
    print(f"Comment sweep: {len(short)} post(s) with a forecast of ours and too few comments. {checked} checked.")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="The coverage alert; with --watch the watchdog; with --comments the comment sweep."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--watch",
        action="store_true",
        help=f"Check only open questions: alert on any open {WATCHDOG_MINUTES} minutes without our forecast.",
    )
    mode.add_argument(
        "--comments",
        action="store_true",
        help="Check that each post with a recent forecast of ours holds our private comments (L5).",
    )
    args = parser.parse_args(argv)
    return run(
        step_summary=os.getenv("GITHUB_STEP_SUMMARY"),
        watch_minutes=WATCHDOG_MINUTES if args.watch else None,
        comment_sweep=args.comments,
    )


if __name__ == "__main__":
    sys.exit(main())
