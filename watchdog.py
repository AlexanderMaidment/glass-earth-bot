"""
The watchdog on forecasts accepted: it looks at what Metaculus holds from us,
not at whether a run started on time.

A run can start on schedule and still send nothing: the daily cap skips a
question, a model keeps failing, the run budget stops the batch, or the
triggers miss for an hour and the next run only starts late. A check on the
timer passes all of those. This one does not.

The rule: an open question that opened WATCHDOG_MINUTES (60) or more ago and
still has no forecast from us is overdue. FutureEval and MiniBench questions
are open about 3 hours (rule, resources page), so an alert at 60 minutes
leaves about two hours to act.

"From us" means Metaculus lists a forecast of ours on the question, or our
ledger has a line for it, or this run sent one. A question with no open time
is left out: its age cannot be told.

Two places use the rule, each with its own data and no network here:
- the bot, at the end of each publishing batch (main.py), on the questions it
  listed: the alert forecast_overdue (alerts.py), error level, once a day per
  question;
- scripts/coverage_alert.py --watch, which reads the open questions itself
  and can run from any scheduler, so that it still speaks when no forecast
  run starts at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable

WATCHDOG_MINUTES = 60


@dataclass(frozen=True)
class WatchedQuestion:
    question_id: int
    post_id: int | None
    url: str | None
    opened: datetime | None
    # A forecast from us is on Metaculus, in the ledger, or sent in this run.
    ours: bool


@dataclass(frozen=True)
class Overdue:
    question: WatchedQuestion
    minutes_open: int

    def detail(self) -> str:
        return f"open {self.minutes_open} minutes with no forecast from us (the watchdog alerts at {WATCHDOG_MINUTES})"


def overdue(
    questions: Iterable[WatchedQuestion],
    now: datetime,
    minutes: int = WATCHDOG_MINUTES,
) -> list[Overdue]:
    """The open questions given that opened `minutes` or more before `now` and have no forecast from us."""
    if minutes < 1:
        raise ValueError("the watchdog needs at least 1 minute")
    found: list[Overdue] = []
    seen: set[int] = set()
    for question in questions:
        if question.ours or question.opened is None or question.question_id in seen:
            continue
        age = now - question.opened
        if age >= timedelta(minutes=minutes):
            seen.add(question.question_id)
            found.append(Overdue(question, int(age.total_seconds() // 60)))
    return found
