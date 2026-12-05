"""
Comments that did not reach Metaculus, and the read-back after publishing.

The library publishes a forecast and then its comment. If the comment's POST
failed, the forecast stood without its reasoning: the question was counted as
failed, the next run skipped it as already forecast, and the comment was never
sent. Now (main.py):

1. A failed comment no longer fails its question. It is tried once more at
   the end of the run.
2. If that fails too, the comment waits, sealed, in
   forecasts/pending_comments.jsonl and the next runs post it. The file is
   public, so the text is encrypted under the ledger key (the same AES-GCM
   box as sealed_ledger.py); a line shows only the post, the question, a
   time and a hash.
3. Every step says so with an alert (alerts.py): comment_reposted when the
   comment got there late, comment_missing while it has not.

Read-back (off by default, GLASS_EARTH_READ_BACK=true switches it on): after
a forecast and its comment are accepted, the bot reads both back. The
forecast comes from /api/posts/<id>/, which the bot reads already. The
comment comes from /api/comments/, and the shape of that answer has NOT been
checked against the live site (no Metaculus call was allowed when this was
written), which is why read-back is off until one call confirms it. A
read-back the bot cannot do or cannot understand is a warning and switches
read-back off for the rest of the run; it never fails a question and never
posts a comment twice.
"""

from __future__ import annotations

import base64
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from sealed_ledger import (
    NONCE_BYTES,
    SALT_BYTES,
    SealError,
    append_json_line,
    canonical_json,
    check_ledger_key,
    open_box,
    read_json_lines,
    sha256_hex,
    utc_text,
)

PENDING_FILE = "forecasts/pending_comments.jsonl"
PENDING_PATH = Path(PENDING_FILE)
# A comment that has waited this long is given up: the alert has been raised
# every day it waited.
MAX_WAIT = timedelta(days=7)
# Waiting comments tried per run. Each failed try can take the library's
# retries (up to about 2.5 minutes), so a run stops at the first failure.
MAX_WAITING_PER_RUN = 20

READ_BACK_ENV = "GLASS_EARTH_READ_BACK"
DEFAULT_READ_BACK = False
# How much of a comment is compared when looking for it in a read-back.
COMPARED_CHARACTERS = 400
FORECAST_TOLERANCE = 1e-6


class ReadBackSettingError(ValueError):
    """GLASS_EARTH_READ_BACK is not a value the bot can use."""


def read_back_from_env(override: str | None = None) -> bool:
    """Whether each published forecast and comment is read back (default: no)."""
    raw = override if override is not None else os.getenv(READ_BACK_ENV)
    if raw is None or raw.strip() == "":
        return DEFAULT_READ_BACK
    text = raw.strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise ReadBackSettingError(
        f"{READ_BACK_ENV} must be true or false, but it is {raw!r}. Leave it unset for false."
    )


def describe(read_back: bool) -> str:
    if read_back:
        return (
            f"Read-back: on ({READ_BACK_ENV}): each forecast and comment is read back after it is posted."
        )
    return (
        f"Read-back: off ({READ_BACK_ENV}). A comment whose post fails is still tried again and, "
        f"if needed, kept sealed for the next run."
    )


############################ COMMENTS THAT WAIT ############################


def seal_comment(*, post_id: int, question_id: int | None, text: str, key: bytes, now: datetime | None = None) -> dict[str, Any]:
    """One line for the pending file: the comment sealed under the ledger key."""
    key = check_ledger_key(key)
    record = {"post_id": post_id, "text": text, "salt": secrets.token_hex(SALT_BYTES)}
    plaintext = canonical_json(record)
    seal_sha256 = sha256_hex(plaintext)
    nonce = secrets.token_bytes(NONCE_BYTES)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, seal_sha256.encode("ascii"))
    return {
        "post_id": post_id,
        "question_id": question_id,
        "added_at_utc": utc_text(now or datetime.now(timezone.utc)),
        "seal_sha256": seal_sha256,
        "box": base64.b64encode(nonce + ciphertext).decode("ascii"),
    }


def open_comment(line: Mapping[str, Any], key: bytes) -> str:
    """The comment text inside a pending line. Raises SealError if it does not open."""
    record = open_box(line.get("seal_sha256"), line.get("box"), key)
    text = record.get("text")
    if record.get("post_id") != line.get("post_id") or not isinstance(text, str) or not text:
        raise SealError("the box does not hold a comment for this post")
    return text


class PendingComments:
    """The append-only file of comments that wait for a later run."""

    def __init__(self, path: Path | str = PENDING_PATH) -> None:
        self.path = Path(path)

    def add(self, *, post_id: int, question_id: int | None, text: str, key: bytes) -> dict[str, Any]:
        line = seal_comment(post_id=post_id, question_id=question_id, text=text, key=key)
        append_json_line(self.path, line)
        return line

    def settle(self, line: Mapping[str, Any], outcome: str) -> None:
        """Mark a waiting comment as posted or given up; it is not tried again."""
        append_json_line(
            self.path,
            {
                "settled": outcome,
                "seal_sha256": line["seal_sha256"],
                "settled_at_utc": utc_text(datetime.now(timezone.utc)),
            },
        )

    def waiting(self) -> list[dict[str, Any]]:
        """
        Comments added and not yet settled, oldest first. An unreadable line
        is skipped (read_json_lines). A file that cannot be read at all
        raises OSError; the bot turns that into an alert and carries on
        (main.py), so a damaged file is said and never stops a forecast run.
        """
        lines = read_json_lines(self.path)
        settled = {line.get("seal_sha256") for line in lines if "settled" in line}
        return [
            line
            for line in lines
            if "box" in line
            and isinstance(line.get("post_id"), int)
            and line.get("seal_sha256") not in settled
        ]


def waited_too_long(line: Mapping[str, Any], now: datetime | None = None) -> bool:
    try:
        added = datetime.strptime(str(line.get("added_at_utc")), "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
    except ValueError:
        return True
    return (now or datetime.now(timezone.utc)) - added > MAX_WAIT


################################ READ-BACK ################################


def forecast_values_in_post(post: Any, question_id: int) -> list[float] | None | bool:
    """
    The values of our latest forecast on a question, as /api/posts/<id>/
    shows them. None: the post shows the question with no forecast of ours.
    False: the question is not in the post, or the answer has another shape,
    so nothing can be said.
    """
    if not isinstance(post, dict):
        return False
    candidates: list[Any] = [post.get("question")]
    group = post.get("group_of_questions")
    if isinstance(group, dict) and isinstance(group.get("questions"), list):
        candidates.extend(group["questions"])
    for question in candidates:
        if not isinstance(question, dict) or question.get("id") != question_id:
            continue
        mine = question.get("my_forecasts")
        if not isinstance(mine, dict):
            return False
        latest = mine.get("latest")
        if latest is None:
            return None
        values = latest.get("forecast_values") if isinstance(latest, dict) else None
        if not isinstance(values, list) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in values
        ):
            return False
        return [float(v) for v in values]
    return False


def sent_values(payload: Mapping[str, Any]) -> list[float] | None:
    """What Metaculus should show for a forecast payload, or None if this cannot be said."""
    if "probability_yes" in payload:
        yes = float(payload["probability_yes"])
        return [1.0 - yes, yes]
    per_category = payload.get("probability_yes_per_category")
    if isinstance(per_category, dict):
        return [float(v) for v in per_category.values()]
    cdf = payload.get("continuous_cdf")
    if isinstance(cdf, list):
        return [float(v) for v in cdf]
    return None


def same_forecast(sent: list[float], shown: list[float]) -> bool:
    """The same numbers; for options, in any order (the site lists them its own way)."""
    if len(sent) != len(shown):
        return False
    in_order = all(abs(a - b) <= FORECAST_TOLERANCE for a, b in zip(sent, shown))
    any_order = all(
        abs(a - b) <= FORECAST_TOLERANCE for a, b in zip(sorted(sent), sorted(shown))
    )
    return in_order or any_order


def _squash(text: str) -> str:
    return " ".join(text.split())[:COMPARED_CHARACTERS]


def comment_in_listing(listing: Any, text: str) -> bool | None:
    """
    Whether a comments listing holds this comment. None: the listing is not
    in the shape expected (a dict with a list under "results", each with a
    "text"), so nothing can be said and nothing is posted again.
    """
    if not isinstance(listing, dict) or not isinstance(listing.get("results"), list):
        return None
    wanted = _squash(text)
    for comment in listing["results"]:
        if not isinstance(comment, dict) or not isinstance(comment.get("text"), str):
            return None
        if _squash(comment["text"]) == wanted:
            return True
    return False
