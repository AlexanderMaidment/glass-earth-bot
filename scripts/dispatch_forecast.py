"""
The third trigger for forecast runs: code only. Nothing here is deployed, and
nothing in this repository runs it.

Why: the forecast workflow (run_bot_on_tournament.yaml) has two triggers
today, GitHub's own cron and the dispatcher on the owner's Windows computer.
GitHub's cron drops firings and the computer can be off, so a question can
close in a gap. This script is a third trigger that shares a failure with
neither: run it on a schedule from somewhere else (any cloud scheduler that
can run Python 3.11 with no packages) and it starts a forecast run, but only
when no run of the workflow was created in the last QUIET_MINUTES. When the
other two triggers are working it does nothing.

What it does, in order:
1. GET  /repos/<repo>/actions/workflows/<workflow>/runs?per_page=1
2. If the newest run was created less than --quiet-minutes ago: stop, exit 0.
3. POST /repos/<repo>/actions/workflows/<workflow>/dispatches  {"ref": ...}

It starts the workflow and nothing else. The workflow keeps its own guards:
it runs only while GLASS_EARTH_LIVE is true, forecast runs queue one at a
time, and the daily cap is unchanged. Starting an extra run never spends
more than the cap allows.

Setup notes (for the owner; none of this has been done):
- Token: a fine-grained personal access token for this one repository with
  "Actions: read and write" and nothing else. Store it only in the
  scheduler's own secret store, as GLASS_EARTH_DISPATCH_TOKEN. It is never
  printed, logged or written to a file by this script.
- Schedule: every 20 minutes, offset from the other two (GitHub 7, 27, 47;
  Windows 9, 29, 49), for example 13, 33, 53.
- Command: python scripts/dispatch_forecast.py
  Try it first with --dry-run, which reads the newest run and says what it
  would do without starting anything.
- Stop it: delete the schedule, or revoke the token.
- Exit codes: 0 a run was started or none was needed; 1 GitHub refused or
  could not be reached (a 401, 403, 404 or 429 is said by number and never
  retried); 2 the settings cannot be used.

Where it can run (setup notes, 8 Dec 2026; nothing here is done):
- The Cloudflare Worker in the repository glass-earth-dispatch-worker is this
  trigger's deployed form: in shadow since 25 Nov 2026 (cron 19,39,59 UTC,
  SHADOW_MODE "true": it logs would_dispatch and starts nothing). Going live
  is its SHADOW_MODE set to "false" and a deploy, a Cloudflare step that
  needs the owner's yes. Its README says the token reached Workers Logs on
  two fires on 25 Nov; rotate it first if that was not done.
- This script is the same trigger for any other scheduler with Python 3.11.

The watchdog (watchdog.py) is the other half: it looks at forecasts accepted,
not at runs started. The bot raises forecast_overdue in every publishing run;
python scripts/coverage_alert.py --watch does the same check from any
scheduler with the repository's packages and METACULUS_TOKEN.

Two triggers at once give one run: a trigger that sees a run created inside
its window starts nothing, and two runs that both get through queue one
behind the other in the workflow's concurrency group, where the second skips
what the first forecast (tests/test_dispatch_forecast.py).

It prints one content-free line per step: no token, no question, no answer
body.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping

TOKEN_ENV = "GLASS_EARTH_DISPATCH_TOKEN"
REPOSITORY_ENV = "GLASS_EARTH_REPOSITORY"
DEFAULT_REPOSITORY = "AlexanderMaidment/glass-earth-bot"
DEFAULT_WORKFLOW = "run_bot_on_tournament.yaml"
DEFAULT_REF = "main"
# The other triggers fire every 20 minutes. A run created inside this window
# means one of them is working, so this one stays out of the way.
DEFAULT_QUIET_MINUTES = 25
API = "https://api.github.com"
TIMEOUT_SECONDS = 30

_REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_WORKFLOW = re.compile(r"[A-Za-z0-9_.-]+\.ya?ml")
_REF = re.compile(r"[A-Za-z0-9_./-]+")

# (method, url, headers, body) -> (status, body bytes). Tests replace it.
Transport = Callable[[str, str, Mapping[str, str], bytes | None], tuple[int, bytes]]


class DispatchError(RuntimeError):
    """GitHub refused a request or could not be reached."""


class SettingError(ValueError):
    """A setting this script cannot use."""


def http_transport(method: str, url: str, headers: Mapping[str, str], body: bytes | None) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, b""
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise DispatchError(f"GitHub could not be reached ({type(error).__name__})") from None


def check_settings(repository: str, workflow: str, ref: str, quiet_minutes: int) -> None:
    if not _REPOSITORY.fullmatch(repository):
        raise SettingError("the repository must look like owner/name")
    if not _WORKFLOW.fullmatch(workflow):
        raise SettingError("the workflow must be a file name ending in .yaml or .yml")
    if not _REF.fullmatch(ref):
        raise SettingError("the ref must be a branch name")
    if not 0 <= quiet_minutes <= 24 * 60:
        raise SettingError("--quiet-minutes must be between 0 and 1440")


def _headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "glass-earth-third-trigger",
    }


def newest_run_created_at(
    transport: Transport, token: str, repository: str, workflow: str
) -> datetime | None:
    """When the newest run of the workflow was created, or None if it has never run."""
    url = f"{API}/repos/{repository}/actions/workflows/{workflow}/runs?per_page=1"
    status, body = transport("GET", url, _headers(token), None)
    if status != 200:
        raise DispatchError(f"listing the workflow's runs was refused (HTTP {status})")
    try:
        runs = json.loads(body)["workflow_runs"]
        if not runs:
            return None
        created = datetime.strptime(runs[0]["created_at"], "%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, KeyError, TypeError, IndexError):
        raise DispatchError("the list of runs was not in the shape expected") from None
    return created.replace(tzinfo=timezone.utc)


def start_run(transport: Transport, token: str, repository: str, workflow: str, ref: str) -> None:
    url = f"{API}/repos/{repository}/actions/workflows/{workflow}/dispatches"
    body = json.dumps({"ref": ref}).encode("utf-8")
    status, _ = transport("POST", url, {**_headers(token), "Content-Type": "application/json"}, body)
    if status != 204:
        raise DispatchError(f"starting the workflow was refused (HTTP {status})")


def decide(newest: datetime | None, now: datetime, quiet_minutes: int) -> tuple[bool, str]:
    """Whether to start a run, and why, in a content-free sentence."""
    if newest is None:
        return True, "the workflow has no run yet"
    age = now - newest
    minutes = int(age.total_seconds() // 60)
    if age < timedelta(minutes=quiet_minutes):
        return False, f"the newest run was created {minutes} minutes ago, inside the {quiet_minutes}-minute window"
    return True, f"the newest run was created {minutes} minutes ago, outside the {quiet_minutes}-minute window"


def run(
    argv: list[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    transport: Transport = http_transport,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    out: Callable[[str], Any] = print,
) -> int:
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description="Start a forecast run if none was created lately.")
    parser.add_argument("--repository", default=environ.get(REPOSITORY_ENV) or DEFAULT_REPOSITORY)
    parser.add_argument("--workflow", default=DEFAULT_WORKFLOW)
    parser.add_argument("--ref", default=DEFAULT_REF)
    parser.add_argument("--quiet-minutes", type=int, default=DEFAULT_QUIET_MINUTES)
    parser.add_argument("--dry-run", action="store_true", help="Say what would happen; start nothing.")
    args = parser.parse_args(argv)
    token = (environ.get(TOKEN_ENV) or "").strip()
    try:
        check_settings(args.repository, args.workflow, args.ref, args.quiet_minutes)
        if not token:
            raise SettingError(f"{TOKEN_ENV} is not set")
    except SettingError as error:
        out(f"Third trigger stopped: {error}.")
        return 2
    try:
        newest = newest_run_created_at(transport, token, args.repository, args.workflow)
        start, why = decide(newest, now(), args.quiet_minutes)
        if not start:
            out(f"Third trigger: no run started, because {why}.")
            return 0
        if args.dry_run:
            out(f"Third trigger (dry run): a run would be started, because {why}. Nothing was started.")
            return 0
        start_run(transport, token, args.repository, args.workflow, args.ref)
    except DispatchError as error:
        out(f"Third trigger failed: {error}. Nothing is tried again until the next scheduled time.")
        return 1
    out(f"Third trigger: started {args.workflow} on {args.ref}, because {why}.")
    return 0


if __name__ == "__main__":
    sys.exit(run())
