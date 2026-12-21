"""
Alerts of glass-earth-bot: nothing the bot gives up on stays silent.

Before this, a question skipped by the daily cap, a question that failed and a
tournament that could not be listed left a line in the run's log and nothing
else. From 3 November to 2 December 2026 the cap skipped 66 questions that
way, and 45 of them never got a forecast (measured from forecasts/spend.jsonl).

Every such event is now an alert, raised inside the run it happened in:
- a GitHub Actions error or warning line the moment it happens (a live run
  shows it in its console, see run_log.py);
- a line in forecasts/alerts.jsonl, which the workflow commits with the
  ledger even when the run fails;
- a list on the run's summary page when the run ends;
- and, for an error-level alert that is new today, a failing exit code after
  all forecasting is done, so that GitHub emails the repository owner. The
  same question and kind fail a run at most once per UTC day, so a question
  the cap skips in every run of a day sends one email, not 72.

A warning that is the same news in every run of a day (ONCE_A_DAY: the season
tournament has no open question; a setting the bot could not use, which is
parity on beside an ensemble above one) is raised at most once per UTC day. The
first run of the day that meets it says it, writes its line and commits it.
Every later run of that day writes nothing for it, so a run with nothing new
to record leaves nothing for the workflow's last step to commit
(scripts/commit_and_push.sh commits only what changed). Its "Alerts:" line
still says the warning was raised earlier today.

GLASS_EARTH_ALERTS=false keeps the lines, the file and the summary and drops
the failing exit code. Unset or true is the default. Any other value stops the
run before it spends.

The repository is public, so an alert never holds question text, model output
or an error message: only the question's ID and address, the kind of event,
and a detail the bot builds itself (an exception's type, an amount of money, a
tournament's id, a model's name).
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sealed_ledger import append_json_line, public_url, read_json_lines
from spend import github_run_url, utc_day

logger = logging.getLogger(__name__)

ALERTS_PATH = Path("forecasts/alerts.jsonl")
LOCAL_ALERTS_PATH = Path("forecasts/dry_run/alerts.jsonl")
ALERTS_VERSION = 1
ALERTS_ENV = "GLASS_EARTH_ALERTS"
# The start of the message a run ends with when it fails on purpose
# (run_log.PUBLIC_EXIT_STARTS lets a quiet console show it).
EXIT_START = "Alert:"
# A detail longer than this is cut: details are short by construction.
MAX_DETAIL_CHARS = 300

# kind: (level, title). An error-level alert can end the run with a failing
# exit code; a warning-level one never does.
KINDS: dict[str, tuple[str, str]] = {
    "skipped_daily_cap": ("error", "Question skipped by the daily cap"),
    "closed_before_forecast": ("error", "Question closed before the bot reached it"),
    "question_failed": ("error", "Question failed"),
    "listing_failed": ("error", "Tournament could not be listed"),
    "no_prize_value": ("error", "Season questions have no prize value"),
    "season_empty": ("warning", "Season tournament has no open question"),
    "left_for_next_run": ("warning", "Questions left for the next run"),
    "left_closing_soon": ("error", "Question left for the next run closes soon"),
    "retry_used": ("warning", "Forecast needed a retry"),
    "fallback_forecaster": ("warning", "Fallback forecaster used"),
    # No longer raised: since L3 no last-resort forecast is ever sent. Kept so
    # that alert files written before it still read.
    "weak_forecast": ("error", "A last-resort forecast was sent on one question"),
    "degraded": ("warning", "Question forecast on the cheaper path"),
    "comment_missing": ("error", "Forecast stands without its comment"),
    # L6: the credit left covers under 14 days at the last 7 days' spending.
    "credit_runway": ("error", "OpenRouter credit runs short"),
    # L4: one model answered empty three times in a row (metered_llm.py).
    "empty_answers": ("error", "A model answered empty three times in a row"),
    # L4: research or a parse failed and the second lab did it instead.
    "second_lab": ("warning", "Second lab stood in"),
    # A key-like string, or a secret's value, was taken out of a comment
    # before it was posted (comments.py, L5).
    "key_in_comment": ("error", "Key-like string removed from a comment"),
    "comment_reposted": ("warning", "Missing comment posted again"),
    "forecast_mismatch": ("error", "Metaculus holds a different forecast from the one sent"),
    "read_back_unavailable": ("warning", "Read-back could not be done"),
    "spend_line_unreadable": ("error", "Unreadable line in the spend record"),
    "model_rested": ("error", "A model that keeps failing is rested"),
    "setting_ignored": ("warning", "A setting could not be used"),
    # The watchdog on forecasts accepted (watchdog.py): an open question with
    # no forecast from us an hour after it opened.
    "forecast_overdue": ("error", "Question open an hour with no forecast from us"),
    # GLASS_EARTH_MAX_FAILED_RUNS: a question that failed in that many runs
    # is not tried again.
    "question_given_up": ("error", "Question given up after failing in several runs"),
    "p2_fell_back": ("warning", "Numeric answer not used and the six percentile path forecast it"),
}

# Kinds raised at most once per UTC day for the same detail. A season with no
# open question is the same news in every run of a day. Written in each run it
# was one line in the file and one commit on main every 20 minutes, up to 72 a
# day (measured on 7 December 2026: each of the first two runs after P1 went
# live pushed a commit for that one line). Every other kind is recorded each
# time it happens, as before.
# An overdue question (the watchdog) is said once a day per question too: a
# question the cap skips stays overdue in every run until it is forecast.
# A setting the bot could not use (setting_ignored) is raised for one thing
# only: parity on beside an ensemble above one, where parity is off for the
# run and every question takes today's path (parity.fit_to_ensemble, Alex's
# ruling 17 of 20 Dec 2026). It stays true run after run until a setting is
# changed. (rule) Alex's ruling 9 of 21 Dec 2026, on that alert: "Once a
# day, as a warning."
ONCE_A_DAY: frozenset[str] = frozenset(
    {"season_empty", "forecast_overdue", "question_given_up", "credit_runway", "setting_ignored"}
)

_SAFE_DETAIL = re.compile(r"[^A-Za-z0-9 .,:;()$%/_=+\-']")


class AlertSettingError(ValueError):
    """GLASS_EARTH_ALERTS has a value the bot cannot use, so the run stops."""


def alerts_enabled_from_env(override: str | None = None) -> bool:
    """Whether a new error-level alert ends the run with a failing exit code (default: yes)."""
    raw = override if override is not None else os.getenv(ALERTS_ENV)
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "":
        return True
    text = raw.strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise AlertSettingError(
        f"{ALERTS_ENV} must be true or false, but it is {raw!r}. Leave it unset to keep alerts on."
    )


def alerts_path(github_actions: bool | None = None, dry_run: bool = False) -> Path:
    """The committed file for a live run on GitHub Actions; an ignored one for any other run."""
    if github_actions is None:
        github_actions = os.getenv("GITHUB_ACTIONS") == "true"
    return ALERTS_PATH if github_actions and not dry_run else LOCAL_ALERTS_PATH


def safe_detail(detail: Any) -> str | None:
    """A detail as one short line of plain characters, or None."""
    if detail is None:
        return None
    text = _SAFE_DETAIL.sub("?", " ".join(str(detail).split()))
    return text[:MAX_DETAIL_CHARS] or None


def _workflow_command_text(text: str) -> str:
    # GitHub's escaping for the message of a workflow command (as in credit.py).
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


@dataclass(frozen=True)
class Alert:
    kind: str
    level: str
    title: str
    question_id: int | None
    url: str | None
    detail: str | None
    # No earlier alert of this kind for this question on this UTC day.
    new_today: bool

    def text(self) -> str:
        where = f"Question {self.question_id}" if self.question_id is not None else "Run"
        if self.url:
            where += f" ({self.url})"
        line = f"{where}: {self.title.lower()}"
        return f"{line}: {self.detail}" if self.detail else line


class AlertBook:
    """The alerts of one run. add() says each one at once; finish() ends the run's account of them."""

    def __init__(
        self,
        *,
        path: Path | None = None,
        run_mode: str = "unknown",
        dry_run: bool = False,
        github_actions: bool | None = None,
        enabled: bool | None = None,
        out: Callable[[str], None] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if github_actions is None:
            github_actions = os.getenv("GITHUB_ACTIONS") == "true"
        self.github_actions = github_actions
        self.dry_run = dry_run
        self.run_mode = run_mode
        self.path = path if path is not None else alerts_path(github_actions, dry_run)
        self.enabled = alerts_enabled_from_env() if enabled is None else enabled
        self._out = out
        self._clock = clock if clock is not None else (lambda: datetime.now(timezone.utc))
        self.alerts: list[Alert] = []
        # Met in this run but raised earlier today (ONCE_A_DAY): not said, not
        # written and not listed again, only counted on the "Alerts:" line.
        self.raised_earlier_today: list[Alert] = []
        self._seen_today: set[tuple[str, int | None, str | None]] | None = None
        # Lines on file by (kind, question id), read once, for times_recorded.
        self._all_counts: dict[tuple[str, Any], int] | None = None
        self._failures: list[tuple[Any, datetime | None, str]] | None = None

    # ------------------------------------------------------------ reading

    @staticmethod
    def _key(kind: str, question_id: Any, detail: str | None) -> tuple[str, int | None, str | None]:
        # A question's alert is keyed by its ID; a run-level one by its detail
        # (which tournament, which file), so two different ones both count.
        if isinstance(question_id, int) and not isinstance(question_id, bool):
            return (kind, question_id, None)
        return (kind, None, detail)

    def _load_seen(self, day: str) -> set[tuple[str, int | None, str | None]]:
        seen: set[tuple[str, int | None, str | None]] = set()
        try:
            lines = read_json_lines(self.path)
        except (OSError, UnicodeDecodeError):  # an unreadable file must never stop a run
            lines = []
        for line in lines:
            if line.get("utc_day") == day and isinstance(line.get("kind"), str):
                seen.add(self._key(line["kind"], line.get("question_id"), line.get("detail")))
        return seen

    # ------------------------------------------------------------ adding

    def add(
        self,
        kind: str,
        *,
        question_id: int | None = None,
        post_id: int | None = None,
        url: str | None = None,
        detail: Any = None,
    ) -> Alert:
        """Raise one alert now. Never raises itself: an alert that cannot be written is logged."""
        if kind not in KINDS:
            raise ValueError(f"Not a kind of alert: {kind!r}")
        level, title = KINDS[kind]
        moment = self._clock()
        day = utc_day(moment)
        detail_text = safe_detail(detail)
        if self._seen_today is None:
            self._seen_today = self._load_seen(day)
        key = self._key(kind, question_id, detail_text)
        alert = Alert(
            kind=kind,
            level=level,
            title=title,
            question_id=question_id if isinstance(question_id, int) else None,
            url=public_url(url, post_id),
            detail=detail_text,
            new_today=key not in self._seen_today,
        )
        self._seen_today.add(key)
        if kind in ONCE_A_DAY and not alert.new_today:
            # Already on file today, from an earlier run or earlier in this
            # one: no line, no workflow command, nothing new to commit.
            self.raised_earlier_today.append(alert)
            logger.info(f"Alert raised earlier today, not recorded again ({level}): {alert.text()}")
            return alert
        self.alerts.append(alert)
        logger.warning(f"Alert ({level}): {alert.text()}")
        if self.github_actions:
            self._say(f"::{level} title={title}::{_workflow_command_text(alert.text())}")
        try:
            append_json_line(
                self.path,
                {
                    "alerts_version": ALERTS_VERSION,
                    "recorded_at_utc": moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "utc_day": day,
                    "kind": kind,
                    "level": level,
                    "question_id": alert.question_id,
                    "post_id": post_id if isinstance(post_id, int) else None,
                    "url": alert.url,
                    "detail": alert.detail,
                    "new_today": alert.new_today,
                    "run_mode": self.run_mode,
                    "dry_run": self.dry_run,
                    "code_commit": os.getenv("GITHUB_SHA"),
                    "run_url": github_run_url(),
                },
            )
        except OSError as error:
            logger.error(f"Could not record an alert in {self.path}: {type(error).__name__}")
        return alert

    def times_recorded(self, kind: str, question_id: int) -> int:
        """How many lines of this kind the file holds for the question, on any day."""
        if self._all_counts is None:
            counts: dict[tuple[str, Any], int] = {}
            try:
                lines = read_json_lines(self.path)
            except (OSError, UnicodeDecodeError):  # an unreadable file must never stop a run
                lines = []
            for line in lines:
                key = (line.get("kind"), line.get("question_id"))
                counts[key] = counts.get(key, 0) + 1
            self._all_counts = counts
        return self._all_counts.get((kind, question_id), 0)

    def failures_counted(self, question_id: int, *, since: datetime, ignore: frozenset[str]) -> int:
        """
        The question's question_failed lines recorded at or after since,
        leaving out those whose detail (the error's type names) names one of
        ignore, and those with no time that can be read. Read once a run.
        """
        if self._failures is None:
            failures: list[tuple[Any, datetime | None, str]] = []
            try:
                lines = read_json_lines(self.path)
            except (OSError, UnicodeDecodeError):  # an unreadable file must never stop a run
                lines = []
            for line in lines:
                if line.get("kind") != "question_failed":
                    continue
                try:
                    when: datetime | None = datetime.strptime(
                        str(line.get("recorded_at_utc")), "%Y-%m-%dT%H:%M:%SZ"
                    ).replace(tzinfo=timezone.utc)
                except ValueError:
                    when = None
                failures.append((line.get("question_id"), when, str(line.get("detail") or "")))
            self._failures = failures
        count = 0
        for failed_id, when, detail in self._failures:
            if failed_id != question_id or when is None or when < since:
                continue
            if ignore & set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", detail)):
                continue
            count += 1
        return count

    def _say(self, text: str) -> None:
        if self._out is not None:
            self._out(text)
            return
        from run_log import show  # here, so that importing alerts never needs run_log first

        show(text)

    # ------------------------------------------------------------ the end of a run

    def counts(self) -> dict[str, int]:
        found: dict[str, int] = {}
        for alert in self.alerts:
            found[alert.kind] = found.get(alert.kind, 0) + 1
        return found

    def _earlier_today_text(self) -> str:
        """What this run met again but did not record (ONCE_A_DAY), or an empty string."""
        found: dict[str, int] = {}
        for alert in self.raised_earlier_today:
            found[alert.kind] = found.get(alert.kind, 0) + 1
        if not found:
            return ""
        parts = ", ".join(f"{count} {kind}" for kind, count in sorted(found.items()))
        return f" Raised earlier today and not recorded again: {parts}."

    def summary_line(self) -> str:
        earlier = self._earlier_today_text()
        if not self.alerts:
            return ("Alerts: none new." if earlier else "Alerts: none.") + earlier
        parts = ", ".join(f"{count} {kind}" for kind, count in sorted(self.counts().items()))
        return f"Alerts: {len(self.alerts)} ({parts})." + earlier

    def finish(self, step_summary: str | None = None) -> str | None:
        """
        Called once, after all forecasting. Writes the run's alerts to the
        summary page and returns the message to end the run with a failing
        exit code, or None. The run fails only on GitHub Actions, only when
        it publishes, only with GLASS_EARTH_ALERTS on, and only for an
        error-level alert that is new today.
        """
        if not self.alerts and not self.raised_earlier_today:
            return None
        if step_summary:
            lines = [f"**{self.summary_line()}**", ""]
            lines += [f"- {alert.level}: {alert.text()}" for alert in self.alerts]
            try:
                with open(step_summary, "a", encoding="utf-8") as file:
                    file.write("\n".join(lines) + "\n\n")
            except OSError as error:
                logger.warning(f"Could not write to the run's summary page: {type(error).__name__}")
        fresh = [a for a in self.alerts if a.level == "error" and a.new_today]
        if not (fresh and self.enabled and self.github_actions and not self.dry_run):
            return None
        kinds = ", ".join(sorted({a.kind for a in fresh}))
        return (
            f"{EXIT_START} {len(fresh)} new error-level alert(s) in this run ({kinds}). Forecasting "
            "finished first. This run ends with a failure on purpose so that GitHub emails you; "
            f"the same question and kind do this at most once per UTC day. Set {ALERTS_ENV}=false "
            "to stop the failing exit code."
        )


def read_alerts(path: Path | str = ALERTS_PATH) -> list[dict[str, Any]]:
    """Every alert on file, oldest first (for the weekly check and the tests)."""
    return read_json_lines(path)


__all__ = [
    "ALERTS_ENV",
    "ALERTS_PATH",
    "Alert",
    "AlertBook",
    "AlertSettingError",
    "EXIT_START",
    "KINDS",
    "LOCAL_ALERTS_PATH",
    "ONCE_A_DAY",
    "alerts_enabled_from_env",
    "alerts_path",
    "read_alerts",
    "safe_detail",
]
