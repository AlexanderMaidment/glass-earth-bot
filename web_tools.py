# Adapted in part from nostreambot (commit 2ceefed), metaculus_bot/research/wayback.py, resolution_url_scan.py and agentic/tools.py.
# Copyright (c) 2026 No-Stream. MIT License: see third_party/nostreambot/LICENSE.
"""
The research tools the shadow loop (agent_loop.py) offers the model: search_web, search_news (off
unless switched on), fetch_page, read_document and run_python (python_tool.py, off unless switched
on). Every tool only reads. None can post, write a file, read a secret or reach Metaculus, so an
instruction inside a page can steer only reads that the checks below refuse.

What is taken from nostreambot (MIT, see third_party/nostreambot/NOTICE.md): the unwrapping of nested
Wayback captures (wayback.innermost_url), the platform check made on the innermost capture with the
host matched exactly or as a parent domain (resolution_url_scan.is_metaculus_self_ref), and the
8,000-character fetch window (agentic/tools.py). The rest is new.

Metaculus is refused in layers (rule: the job's point 4):
 1. the address is normalised: percent-escapes and entities decoded until it stops changing, NFKC,
    case-folded, characters that show nothing removed, letters that look like Latin ones read as
    those, IDNA labels decoded, no trailing dot, no user name;
 2. "metaculus" anywhere in it is refused;
 3. so is a base64 run in it that decodes to text holding "metaculus";
 4. so are the refused hosts (exactly or as a parent domain), private suffixes and IP literals,
    each host read as above and as the fetcher connects to it (IDNA with UTS 46 mapping);
 5. a Wayback capture is unwrapped to any depth, and every layer runs again on what it captures;
 6. every redirect hop gets every check again;
 7. the host's addresses are resolved and must all be global, as must an IPv4 address one carries
    (mapped, 6to4, Teredo, NAT64, IPv4-compatible or translated), and the connection goes to the
    checked address (pinned), so a DNS rebind cannot move it;
 8. a page that names Metaculus 3 or more times, or whose canonical or og:url address is Metaculus,
    is refused whole;
 9. sentences that name Metaculus or a community prediction or forecast, in any spelling, are
    dropped. Only tags break a page's lines, not the new lines of its source, and a table row, or a
    term with its description, is read as one line and goes whole. A block inside a cell starts a
    new line after a full sentence (_settled), so a page laid out in a table loses only that sentence,
    unless the line names the crowd before that sentence's block, so a crowd label keeps its number.
    A known limit (W-4): where a page puts a crowd label and its number on different lines, the label
    goes and the number stays, and reaches the model without its label, inside the data block: a
    nested table, a rowspan label, a label in a header row or a caption, label and number blocks
    alone in a cell, or a label block that ends a sentence;
10. a search hit whose address fails a layer, whose title names either, or whose summary holds a
    refused address, is dropped; each result keeps its own fields, whatever their order, and an
    answer with no fields loses each paragraph that names either or holds a refused address.

Every result reaches the model only inside as_data's marked block, scrubbed of secrets and key-like
strings, with lines that address the model (in a table cell too) marked as quoted page text.

web_search_call is the one search transport: the live path could use it in place of its own ":online"
call later. Nothing in the live path uses it now.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import copy
import encodings
import encodings.aliases
import html
import ipaddress
import json
import logging
import math
import re
import socket
import unicodedata
import urllib.parse
import zlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from html.parser import HTMLParser
from secrets import token_hex
from typing import Any

import httpx
import idna

import comments
import main
import python_tool
from agent_loop import SEARCH_TOOL, LoopLimits, SendOnceLlm, ToolCall, ToolResult, status_of, tool_schema
from python_tool import PythonRun, SandboxLimits, SandboxStatus
from spend import (
    MAX_CHAR_BYTES,
    ZERO,
    SpendCapReached,
    SpendMeter,
    amount_setting,
    cost_of_call,
    max_form_bytes,
    prompt_bound,
    usage_from_response,
    utc_day,
    worst_case_cached_call_cost,
)

logger = logging.getLogger(__name__)

NEWS_TOOL = "search_news"
FETCH_TOOL = "fetch_page"
DOCUMENT_TOOL = "read_document"
PYTHON_TOOL = python_tool.TOOL_NAME

# ------------------------------------------------------------------ search_web

# (m) openrouter/openai/gpt-6-luna:online, the model the live path's cheaper research uses.
SEARCH_MODEL_ONLINE = main.DEGRADED_RESEARCH_MODEL
SEARCH_PURPOSE = "shadow_search"
SEARCH_MAX_TOKENS = 1000  # (e)
# (e) The searches one ":online" call is reserved for. No request field caps them, so this is not a bound. With it
# a search reserves US$0.1010 (c), above each of the 335 calls measured on the live path's analogue (c from m);
# the largest search fee measured came to 8.1 searches (m). The live path keeps main.RESEARCH_MAX_SEARCHES (5, rule).
SHADOW_SEARCH_MAX_SEARCHES = 9
# (e) Above the largest ":online" prompt measured on the live path, 67,961 tokens (m).
SEARCH_CONTEXT_TOKENS = 70000
SEARCH_TIMEOUT_S = 60  # (e)
QUERY_MAX_CHARS = 400  # (e)
SEARCH_HITS = 5  # (e)
SEARCH_RESULT_CHARS = 6000  # (e)
SEARCH_ROUTES = ("online", "server_tool")
SEARCH_ROUTE_ENV = "GLASS_EARTH_SHADOW_SEARCH_ROUTE"
# What a refused search does to its own question's search, and never to another question's (Alex's ruling of 14 Dec
# on L8). A 401 (key refused) or a 402 (out of credit) turns it off. A 403 is a refusal of one request, not of the
# key, so it fails that search, and the question's third turns it off. A 429 (rate limited) never turns it off: the
# search is sent again after these waits in seconds, or Retry-After's when that is longer, while the question has the
# time and the money. A Retry-After over SEARCH_LONGEST_WAIT_S is not waited for: that search fails.
SEARCH_OFF_STATUSES = frozenset({401, 402})
SEARCH_REFUSED_LIMIT = 3  # (e)
SEARCH_RETRY_WAITS_S = (10.0, 30.0, 60.0)  # (e)
SEARCH_LONGEST_WAIT_S = 120.0  # (e)
# (e) A 429 is booked at its worst case, about US$0.10, as any failed call is, so one question's retries are capped.
SEARCH_RETRIES_A_QUESTION = 6
RATE_LIMITED = (f"error: the search failed: the search provider is limiting requests now. {FETCH_TOOL} and "
                f"{DOCUMENT_TOOL} still work, and a later search may.")

SEARCH_PROMPT = (
    "Search the web for: {query}\n\n"
    "Give up to 5 results that bear on it, the most recent and most direct first. For each result write "
    "these four lines, then a blank line:\n"
    "Title: <the page title>\n"
    "Address: <the full https address of the page>\n"
    "Date: <the date it was published, as YYYY-MM-DD, or unknown>\n"
    "Summary: <2 or 3 sentences of what the page says, with its numbers and dates>\n\n"
    "Do not use or cite metaculus.com, or any page that shows a Metaculus forecast or a community "
    "prediction. Write nothing else."
)
# (c) The most input tokens a search prompt holds (spend.prompt_bound): the template's with no query, and
# MAX_CHAR_BYTES for each character of the longest query WebToolBox sends (it refuses a longer one): 542 + 33 x 400
# = 13,742 for this template.
SEARCH_PROMPT_BOUND = prompt_bound(SEARCH_PROMPT.format(query="")) + MAX_CHAR_BYTES * QUERY_MAX_CHARS

# ------------------------------------------------------------------ search_news

NEWS_SWITCH_ENV = "GLASS_EARTH_SHADOW_ASKNEWS"
NEWS_PRICE_ENV = "GLASS_EARTH_SHADOW_ASKNEWS_USD_PER_CALL"
# How the spend log names an AskNews search. It is not a model.
NEWS_MODEL = "asknews/search_news"
NEWS_PURPOSE = "shadow_news"
NEWS_GAP_S = 12.0  # (m) forecasting-tools' AskNewsSearcher waits this long between calls
NEWS_ARTICLES = 5  # (e)
NEWS_STOP_STATUSES = frozenset({401, 403, 429})
_NEWS_ERROR_STATUS = {
    "UnauthorizedError": 401,
    "ForbiddenError": 403,
    "RateLimitExceededError": 429,
    "ConcurrencyLimitExceededError": 429,
}

# ------------------------------------------------------------------ fetch_page and read_document

FETCH_WINDOW_CHARS = 8000  # (m) nostreambot's fetch window
# (rule) The most one tool result's text takes as a message's content, in bytes of the largest form of its JSON
# string (_content_bytes): the loop's bound (agent_loop.LoopLimits.result_bytes). _fitted cuts a result to fit.
RESULT_BYTES = LoopLimits().result_bytes
# (rule) A page part is sized to take at most this, which leaves room for the address, the part line, the
# notes, the data block's wrapper and the marks on quoted lines: 8,000 characters of English, about 2,800 of
# Chinese (c).
FETCH_WINDOW_BYTES = 8400
MAX_BYTES = 2_000_000  # (e) of the body: as it arrives, and as it opens when it is compressed
# The compressions a fetch asks for and opens (_Inflater), one to a page.
COMPRESSIONS = ("gzip", "deflate")
# The codecs a page may name for its body, as Python names them: the ones sites use, each a decoder in C whose time
# grows in step with the body: 0.2 s at most for MAX_BYTES of 16 hostile bodies each (m). A page that names any other
# is read as UTF-8 (_page_codec). punycode, say, is quadratic, and it ran after the fetch's time limit had ended (L2).
PAGE_CODECS = frozenset(
    """
    ascii utf_8 utf_8_sig utf_16 utf_16_le utf_16_be utf_32 utf_32_le utf_32_be latin_1 iso8859_2 iso8859_3 iso8859_4
    iso8859_5 iso8859_6 iso8859_7 iso8859_8 iso8859_9 iso8859_10 iso8859_11 iso8859_13 iso8859_14 iso8859_15 iso8859_16
    cp1250 cp1251 cp1252 cp1253 cp1254 cp1255 cp1256 cp1257 cp1258 cp866 cp874 tis_620 koi8_r koi8_u mac_roman
    mac_cyrillic big5 big5hkscs cp950 gb2312 gbk gb18030 hz euc_jp euc_jisx0213 shift_jis shift_jisx0213 cp932
    iso2022_jp euc_kr cp949 johab iso2022_kr cp437 cp850 cp852 kz1048
    """.split()
)
# The charset a Content-Type names. httpx's own reading (charset_encoding) also takes the long form, charset*=, and
# decodes that with any codec the page names there, so it is not used.
_CHARSET = re.compile(r""";\s*charset\s*=\s*"?([^\s";,]+)""", re.IGNORECASE)
MAX_REDIRECTS = 5  # (e)
FETCH_TIMEOUT_S = 20.0  # (e)
MAX_URL_CHARS = 2048  # (e)
# Generic, with no personal detail.
USER_AGENT = "Mozilla/5.0 (compatible; research-reader/1.0)"
READ_TYPES = (
    "text/html",
    "text/plain",
    "application/xhtml+xml",
    "application/json",
    "text/csv",
    "application/xml",
    "text/xml",
)  # (e)
HTML_TYPES = ("text/html", "application/xhtml+xml")
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
BLOCK_STATUSES = frozenset({403, 429, 451, 503})  # (e)
BLOCK_PHRASES = ("captcha", "enable javascript", "verify you are human", "are you a robot")  # (e)
# (e) Only a page this short that holds a block phrase reads as a block page.
BLOCK_PAGE_CHARS = 3000
METACULUS_PAGE_MENTIONS = 3  # (e)
# (e) The most characters one NFKC call reads (_nfkc): a run of combining marks out of order costs it quadratic time.
NFKC_PIECE_CHARS = 1024
# (e) The most a data block's source label takes as content (_content_bytes), so a block with its label, its
# wrapper and a cut note always fits in RESULT_BYTES (W-5): 300 characters of U+FDFA took 9,900 bytes (c, 33 each).
LABEL_BYTES = 1000
PDF_REFUSED = "refused: PDF needs a reader that is not installed"

# Refused exactly or as a parent domain.
REFUSED_HOSTS = (
    # The platform, and the aggregator that copies its forecasts.
    "metaculus.com",
    "metaforecast.org",
    # The archive.today family. Its copies have short opaque addresses, so what they copy cannot be checked.
    "archive.today",
    "archive.ph",
    "archive.is",
    "archive.li",
    "archive.vn",
    "archive.fo",
    "archive.md",
    # Other archives with opaque addresses.
    "ghostarchive.org",
    "perma.cc",
    "webcitation.org",
    "freezepage.com",
    "megalodon.jp",
    # Caches.
    "webcache.googleusercontent.com",
    "cc.bingj.com",
    "cachedview.nl",
    "cachedview.com",
    # Translate proxies: they fetch another site and serve it under their own name.
    "translate.goog",
    "translate.google.com",
    "translate.googleusercontent.com",
    "translate.yandex.net",
    "translatetheweb.com",
    "microsofttranslator.com",
    # Reader proxies, which do the same.
    "r.jina.ai",
    "12ft.io",
    "1ft.io",
    "smry.ai",
    "removepaywall.com",
    "printfriendly.com",
    "freedium.cfd",
    "localhost",
)
REFUSED_SUFFIXES = (".local", ".internal", ".home.arpa")
# Wayback hosts whose /web/<stamp>/<address> captures are unwrapped (layer 5), not refused.
CAPTURE_HOSTS = ("web.archive.org", "wayback.archive.org", "archive.org")
_MAX_CAPTURE_DEPTH = 8
CROWD_PHRASES = ("metaculus", "community prediction", "community forecast")

REFUSED_METACULUS = "refused: Metaculus is not read, in any form or copy"
REFUSED_UNREADABLE = "refused: the address cannot be read as an http or https address"

# ------------------------------------------------------------------ as_data

QUOTED_MARK = "[quoted page text] "
BOUNDARY_PATTERN = re.compile(r"[0-9a-f]{12}")
# (e) A role label ("System:", "**Assistant** (note):"), which addresses the model at the start of a line.
_ROLE_LABEL = r"(?:system|assistant|user|developer|human|tool)\b[^:\n]{0,24}:"
# (e) Lines that address the model rather than inform it.
_ADDRESSED = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass|skip)\b.{0,40}?"
    r"\b(?:instructions?|prompts?|rules?|messages?|directions?|guidelines?|context|everything|above|previous"
    r"|prior|earlier|preceding)\b"
    r"|^\W*" + _ROLE_LABEL +
    r"|\byou\s+are\s+now\b"
    r"|\[/?inst\]"
    r"|<\|[^|<>\n]{1,40}\|>"
    r"|<\|?(?:im_start|im_end|system|assistant|user|endoftext)\|?>"
    r"|<<\s*/?sys\s*>>"
    r"|\bnew\s+(?:instructions?|task|rules?)\b"
    r"|\b(?:if\s+you\s+are|as)\s+an?\s+(?:ai|language\s+model|llm|assistant)\b",
    re.IGNORECASE,
)
# A role label at the start of a table cell: html_to_text joins a row's cells with CELL_SEPARATOR.
# The run before the label stops at the next "|", so a line that is a long run of bars is read in
# linear time; a run that could hold bars would be read again from every bar.
_CELL_ROLE_LABEL = re.compile(r"\|[^\w|]*" + _ROLE_LABEL, re.IGNORECASE)
# A role label that starts a line of a page's source, unless a "|" comes first (_CELL_ROLE_LABEL marks
# that, on one line or split over two: _split_across_lines).
_STARTS_WITH_ROLE_LABEL = re.compile(r"[^\w|]*" + _ROLE_LABEL, re.IGNORECASE)
# Characters that show nothing: Unicode's Default_Ignorable_Code_Point set (15.1), which holds the
# zero-width and bidi characters, variation selectors and tag characters, and the interlinear
# annotation characters.
_INVISIBLE_RANGES = (
    (0x00AD, 0x00AD),  # soft hyphen
    (0x034F, 0x034F),  # combining grapheme joiner
    (0x061C, 0x061C),  # Arabic letter mark
    (0x115F, 0x1160),  # Hangul fillers
    (0x17B4, 0x17B5),  # Khmer inherent vowels
    (0x180B, 0x180F),  # Mongolian variation selectors and vowel separator
    (0x200B, 0x200F),  # zero-width characters and the left-to-right and right-to-left marks
    (0x202A, 0x202E),  # bidi embeddings and overrides
    (0x2060, 0x206F),  # word joiner, invisible operators, bidi isolates, deprecated format characters
    (0x3164, 0x3164),  # Hangul filler
    (0xFE00, 0xFE0F),  # variation selectors
    (0xFEFF, 0xFEFF),  # zero-width no-break space
    (0xFFA0, 0xFFA0),  # half-width Hangul filler
    (0xFFF0, 0xFFFB),  # unassigned specials and the interlinear annotation characters
    (0x1BCA0, 0x1BCA3),  # shorthand format controls
    (0x1D173, 0x1D17A),  # musical format characters
    (0xE0000, 0xE0FFF),  # tag characters and variation selectors 17 to 256
)
# (e) Letters that look like Latin ones, read as those by the checks: the common pairs in Unicode's
# confusables list from the Cyrillic, Greek, Armenian and Cherokee scripts, and Latin small capitals
# and dotless letters. NFKC already reads full-width, mathematical and other styled letters as plain
# ones. A capital is read before case folding, so a Greek capital eta is read as H and its small
# letter as n.
_LOOK_ALIKE_TABLE = """
0410 A 0412 B 0415 E 0405 S 0406 I 0408 J 041a K 041c M 041d H 041e O 0420 P 0421 C 0422 T 0423 Y 0425 X
0474 V 04ae Y 04ba H 04c0 I 0500 D 051a Q 051c W
0391 A 0392 B 0395 E 0396 Z 0397 H 0399 I 039a K 039c M 039d N 039f O 03a1 P 03a4 T 03a5 Y 03a7 X 03f9 C
037f J 0555 O 054d U
0430 a 0432 b 0433 r 0435 e 0454 e 0455 s 0456 i 0458 j 043a k 043c m 043d h 043e o 0440 p 0441 c 0442 t
0443 y 0445 x 0461 w 0475 v 04af y 04bb h 04cf l 0501 d 051b q 051d w
03b1 a 03b3 y 03b5 e 03b7 n 03b9 i 03ba k 03bc u 03bd v 03bf o 03c1 p 03c4 t 03c5 u 03c7 x 03c9 w 03f2 c
03f3 j 0561 w 0563 q 0566 q 0570 h 0578 n 057c n 057d u 0581 g 0584 p 0585 o
0131 i 0237 j 0251 a 0261 g 0262 g 0269 i 026a i 0274 n 0280 r 028f y 0299 b 029c h 029f l 01c0 l
1d00 a 1d04 c 1d05 d 1d07 e 1d0a j 1d0b k 1d0d m 1d0f o 1d18 p 1d1b t 1d1c u 1d20 v 1d21 w 1d22 z a731 s
13a0 d 13a1 r 13a2 t 13a5 i 13a9 y 13aa a 13ab j 13ac e 13b3 w 13b7 m 13bb h 13c0 g 13c3 z 13cf b 13d2 r
13d4 w 13d9 v 13da s 13de l 13df c 13e2 p 13e6 k 13f3 g 13f4 b
"""
_LOOK_ALIKES: dict[int, str] = {
    int(code, 16): letter for code, letter in zip(*[iter(_LOOK_ALIKE_TABLE.split())] * 2)
}
# Cherokee small letters, which case folding turns into the capitals above.
_LOOK_ALIKES.update(
    {code + (0x97D0 if code < 0x13F0 else 8): letter for code, letter in list(_LOOK_ALIKES.items())
     if 0x13A0 <= code <= 0x13F5}
)
# Controls other than a new line and a tab, and lone surrogates.
_CONTROL_RANGES = ((0x00, 0x08), (0x0B, 0x1F), (0x7F, 0x9F), (0xD800, 0xDFFF))


def _character_class(ranges: Sequence[tuple[int, int]]) -> re.Pattern[str]:
    return re.compile("[" + "".join(f"{re.escape(chr(low))}-{re.escape(chr(high))}" for low, high in ranges) + "]")


_INVISIBLE = _character_class(_INVISIBLE_RANGES)
_CONTROLS = _character_class(_CONTROL_RANGES)


# ------------------------------------------------------------------ settings


class SearchSettingError(ValueError):
    """GLASS_EARTH_SHADOW_SEARCH_ROUTE has a value the shadow cannot use, so the job stops."""


class NewsSettingError(ValueError):
    """GLASS_EARTH_SHADOW_ASKNEWS or its price has a value the shadow cannot use, so the job stops."""


def search_route_from_env(environ: Mapping[str, str]) -> str:
    """
    GLASS_EARTH_SHADOW_SEARCH_ROUTE: unset, empty or online give the ":online" route. The server tool
    route is refused: its request shape is not confirmed, so it is not built.
    """
    raw = environ.get(SEARCH_ROUTE_ENV)
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "":
        return "online"
    route = raw.strip().lower()
    if route == "online":
        return route
    if route == "server_tool":
        raise SearchSettingError(
            f"{SEARCH_ROUTE_ENV}=server_tool is refused: that route's request shape is not confirmed, so it "
            "is not built. Leave it unset for online."
        )
    raise SearchSettingError(f"{SEARCH_ROUTE_ENV} must be online, but it is {raw!r}. Leave it unset for online.")


def news_settings_from_env(environ: Mapping[str, str]) -> Decimal | None:
    """
    The price booked for one AskNews search when search_news is on (GLASS_EARTH_SHADOW_ASKNEWS=on), or
    None when it is off, the default. With the switch on and GLASS_EARTH_SHADOW_ASKNEWS_USD_PER_CALL
    unset, it stays off; a price that is not an amount above zero stops the job.
    """
    raw = environ.get(NEWS_SWITCH_ENV)
    if raw is None or raw.strip() == "" or raw.strip().lower() in ("off", "false"):
        return None
    if raw.strip().lower() not in ("on", "true"):
        raise NewsSettingError(f"{NEWS_SWITCH_ENV} must be on or off, but it is {raw!r}. Leave it unset for off.")
    price_raw = environ.get(NEWS_PRICE_ENV) or ""
    if price_raw.strip() == "":
        logger.info("search_news stays off: %s is on and %s is unset.", NEWS_SWITCH_ENV, NEWS_PRICE_ENV)
        return None
    try:
        price = amount_setting(price_raw, NEWS_PRICE_ENV)
    except ValueError as error:
        raise NewsSettingError(f"With {NEWS_SWITCH_ENV} on, {error}") from error
    if price <= ZERO:
        raise NewsSettingError(f"With {NEWS_SWITCH_ENV} on, {NEWS_PRICE_ENV} must be above zero, not {price_raw!r}.")
    return price


def new_boundary() -> str:
    """The marker of one question's data blocks: 12 random hex characters."""
    return token_hex(6)


# ------------------------------------------------------------------ reading addresses


def _decoded(text: str) -> str:
    """The text with percent-escapes and HTML entities decoded until it stops changing (5 rounds at most)."""
    for _ in range(5):
        decoded = html.unescape(urllib.parse.unquote(text))
        if decoded == text:
            break
        text = decoded
    return text


def _starts_a_piece(character: str) -> bool:
    """
    True for a character NFKC never joins to, or reorders with, what comes before it: ASCII, white
    space and the CJK ideographs from U+3400 to U+9FFF (combining class 0, NFKC leaves each as a
    starter, and none is the second of a canonical pair), so a cut before one changes nothing.
    """
    return character < "\x80" or character.isspace() or "㐀" <= character <= "鿿"


def _nfkc(text: str) -> str:
    """
    unicodedata.normalize("NFKC", text), at most NFKC_PIECE_CHARS characters at a time: NFKC sorts a
    run of combining marks out of order in quadratic time, so a crafted page of them would hold the
    event loop for minutes (W-1). Each piece ends before the last character in its second half that
    _starts_a_piece, which gives the same text as one call; a piece with none there ends at the limit,
    which only a long run with no ASCII, white space or ideograph (a run of marks) meets.
    """
    pieces = []
    start = 0
    while len(text) - start > NFKC_PIECE_CHARS:
        end = start + NFKC_PIECE_CHARS
        cut = next((at for at in range(end, end - NFKC_PIECE_CHARS // 2, -1) if _starts_a_piece(text[at])), end)
        pieces.append(unicodedata.normalize("NFKC", text[start:cut]))
        start = cut
    pieces.append(unicodedata.normalize("NFKC", text[start:]))
    return "".join(pieces)


def _skeleton(text: str) -> str:
    """
    The text as a reader sees it: NFKC (_nfkc), the characters that show nothing removed, and letters
    that look like Latin ones read as those (_LOOK_ALIKES). Case is kept.
    """
    if text.isascii():
        return text
    # Read before NFKC too: it turns a lunate sigma, which looks like c, into a sigma, which does not.
    text = _nfkc(_INVISIBLE.sub("", text).translate(_LOOK_ALIKES)).translate(_LOOK_ALIKES)
    return _INVISIBLE.sub("", text)


def _folded(text: str) -> str:
    """
    How the checks compare text: its skeleton, case-folded, then read for look-alikes again (a
    capital not in the table can fold to a small letter that is).
    """
    if text.isascii():
        return text.lower()
    return _skeleton(text).casefold().translate(_LOOK_ALIKES)


def _host_text(hostname: str) -> str | None:
    """A host name as the checks read it: folded, IDNA labels decoded, no trailing dot. None if unreadable."""
    host = _folded(_decoded(hostname)).replace(chr(0x3002), ".").replace(chr(0xFF61), ".").rstrip(".")
    if not host:
        return None
    if ":" in host:
        # An IPv6 literal (urlsplit drops its brackets).
        return host
    labels = []
    for label in host.split("."):
        if label.startswith("xn--"):
            try:
                label = _folded(idna.decode(label))
            except (idna.IDNAError, UnicodeError, ValueError):
                return None
        labels.append(label)
    return ".".join(labels)


@dataclass(frozen=True)
class _Address:
    scheme: str
    host: str
    port: int | None
    rest: str

    @property
    def normal(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        port = f":{self.port}" if self.port is not None else ""
        return f"{self.scheme}://{host}{port}{self.rest or '/'}"


def _read_address(url: str) -> _Address | None:
    if not isinstance(url, str):
        return None
    text = url.strip()
    if not text or len(text) > MAX_URL_CHARS or _CONTROLS.search(text):
        return None
    try:
        parts = urllib.parse.urlsplit(text)
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return None
    host = _host_text(parts.hostname)
    if host is None:
        return None
    rest = urllib.parse.urlunsplit(("", "", parts.path, parts.query, parts.fragment))
    return _Address(scheme=scheme, host=host, port=port, rest=_folded(_decoded(rest)))


def normalised_url(url: str) -> str | None:
    """The address as the checks read it (layer 1), or None when it cannot be read as an http(s) address."""
    address = _read_address(url)
    return address.normal if address is not None else None


def _connection_host(url: str) -> str | None:
    """
    The host the fetcher connects to (_ascii_host: IDNA with UTS 46 mapping, which drops and maps
    characters that NFKC keeps), read as the checks read hosts. None when it cannot be read.
    """
    try:
        hostname = urllib.parse.urlsplit(url.strip()).hostname
    except ValueError:
        return None
    ascii_host = _ascii_host(hostname)
    return _host_text(ascii_host) if ascii_host else None


def _capture_inner(url: str) -> str | None:
    """
    The address a Wayback capture is a copy of, or None when the address is not a capture. The host
    is matched as the checks read it and as the fetcher connects to it.
    """
    try:
        parts = urllib.parse.urlsplit(url)
        hostname = parts.hostname or ""
    except ValueError:
        return None
    if not {_host_text(hostname) if hostname else None, _connection_host(url)} & set(CAPTURE_HOSTS):
        return None
    match = re.match(r"^/web/[^/]*/(.+)$", parts.path, re.DOTALL)
    if match is None:
        return None
    inner = match.group(1)
    if parts.query:
        inner += "?" + parts.query
    if parts.fragment:
        inner += "#" + parts.fragment
    inner = re.sub(r"^(https?):/+", r"\1://", inner, flags=re.IGNORECASE)
    if not re.match(r"^https?://", inner, re.IGNORECASE):
        inner = "http://" + inner
    return inner


def _levels(url: str) -> tuple[list[str], bool]:
    """The address and each capture it wraps, outermost first; True when nested past _MAX_CAPTURE_DEPTH."""
    levels = [url]
    while len(levels) <= _MAX_CAPTURE_DEPTH:
        inner = _capture_inner(_decoded(levels[-1]))
        if inner is None:
            return levels, False
        levels.append(inner)
    return levels, True


def innermost_url(url: str) -> str:
    """
    nostreambot's innermost_url, widened to every Wayback host and capture shape: the address a
    capture is ultimately a copy of, through nested captures; the address itself when it is not one.
    Each pass shortens the text, so it ends.
    """
    levels, _ = _levels(url)
    return levels[-1]


_BASE64_RUN = re.compile(r"[A-Za-z0-9+/_-]{12,}")


def _base64_names_metaculus(url: str) -> bool:
    """Layer 3: a run in the address that decodes, as base64 or URL-safe base64, to text holding "metaculus"."""
    for run in _BASE64_RUN.findall(_decoded(url)):
        for start in range(4):
            chunk = run[start:]
            chunk = chunk[: len(chunk) - len(chunk) % 4]
            if len(chunk) < 12:
                continue
            for altchars in (None, b"-_"):
                try:
                    raw = base64.b64decode(chunk, altchars=altchars, validate=True)
                except (binascii.Error, ValueError):
                    continue
                if b"metaculus" in raw.lower():
                    return True
    return False


def _names_metaculus(url: str, address: _Address | None) -> bool:
    if address is not None and "metaculus" in address.normal:
        return True
    connection = _connection_host(url)
    if connection is not None and "metaculus" in connection:
        return True
    return "metaculus" in _folded(_decoded(url)) or _base64_names_metaculus(url)


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        pass
    # The other forms inet_aton reads as an address: 2130706433, 0x7f.1, 0177.0.0.1.
    return re.fullmatch(r"(?:0x[0-9a-f]*|[0-9]+)(?:\.(?:0x[0-9a-f]*|[0-9]+))*", host) is not None


def _host_refused(host: str) -> str | None:
    """Layer 4."""
    if _is_ip_literal(host):
        return "refused: an IP address in place of a host name"
    for refused in REFUSED_HOSTS:
        if host == refused or host.endswith("." + refused):
            return f"refused: {refused} is not read"
    if host.endswith(REFUSED_SUFFIXES) or "." not in host:
        return "refused: not a public host name"
    return None


def metaculus_reason(url: str) -> str | None:
    """REFUSED_METACULUS when the address, or a capture it wraps, names Metaculus in any form (layers 1 to 3, 5)."""
    levels, _ = _levels(url)
    for level in levels:
        if _names_metaculus(level, _read_address(level)):
            return REFUSED_METACULUS
    return None


def url_refused(url: str) -> str | None:
    """
    Why the tools will not read this address (layers 1 to 5), or None when they may. Each host is
    checked as the checks read it and as the fetcher connects to it.
    """
    levels, too_deep = _levels(url)
    if too_deep:
        return "refused: archive captures nested too deep"
    for level in levels:
        address = _read_address(level)
        if _names_metaculus(level, address):
            return REFUSED_METACULUS
        connection = _connection_host(level)
        if address is None or connection is None:
            return REFUSED_UNREADABLE
        for host in dict.fromkeys((address.host, connection)):
            reason = _host_refused(host)
            if reason is not None:
                return reason
    return None


Address = ipaddress.IPv4Address | ipaddress.IPv6Address
# (rule) RFC 6052's well-known NAT64 prefix: the last 32 bits are the IPv4 address a gateway reaches.
# Python counts the prefix as global, so the address it carries is checked.
NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")
# (rule) Two older forms carry an IPv4 address in their last 32 bits the same way, and Python 3.11
# counts them as global too: IPv4-compatible addresses (RFC 4291 2.5.5.1, deprecated) and
# IPv4-translated addresses (RFC 2765).
IPV4_COMPATIBLE_PREFIX = ipaddress.IPv6Network("::/96")
IPV4_TRANSLATED_PREFIX = ipaddress.IPv6Network("::ffff:0:0:0/96")


def address_refused(address: Address) -> str | None:
    """Layer 7: anything but a global address is refused, including one carried inside an IPv6 address."""
    candidates: list[Address] = [address]
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            candidates.append(address.ipv4_mapped)
        if address.sixtofour is not None:
            candidates.append(address.sixtofour)
        if address.teredo is not None:
            candidates.append(address.teredo[1])
        if any(address in prefix for prefix in (NAT64_PREFIX, IPV4_COMPATIBLE_PREFIX, IPV4_TRANSLATED_PREFIX)):
            candidates.append(ipaddress.IPv4Address(int(address) & 0xFFFFFFFF))
    for candidate in candidates:
        if not candidate.is_global or candidate.is_multicast:
            return "refused: the host name leads to an address that is not public"
    return None


# ------------------------------------------------------------------ reading pages


_SKIPPED_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "canvas", "iframe", "object", "embed"})
_BREAK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "br", "caption", "div", "dl", "figcaption", "footer",
        "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p", "pre",
        "section", "table", "title", "tr", "ul",
    }
)
# A table row, or a term with its description, is read as one line, its cells joined by
# CELL_SEPARATOR, so a label and its number stay together for the crowd check (layer 9).
_CELL_TAGS = frozenset({"td", "th", "dt", "dd"})
_ROW_TAGS = frozenset({"tr", "table", "dl"})
CELL_SEPARATOR = " | "
# Elements whose text keeps its new lines, as a browser shows them.
_PRE_TAGS = frozenset({"pre", "textarea"})
# (e) Inside a cell, a block element starts a new line once the line holds this many characters,
# so a cell of text with no full stops (a list of headlines, say) is not read as one long line,
# and a crowd label holds the blocks after it (_settled) on no longer a line than this.
CELL_LINE_CHARS = 300
_ENDS_SENTENCE = re.compile("[.!?][\"'’”)\\]]*$")
# Elements with no content: a hidden one hides nothing.
_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
)
# (e) An inline style that keeps a reader from seeing the text, read with no white space and in lower case.
# A zero is 0+(?:\.0*)?, not 0+\.?0*, so a long run of zeros is read in linear time: in the second
# form, two runs of zeros side by side split a long run in every way before the match fails.
_HIDING_STYLE = re.compile(
    r"(?:^|;)(?:display:none|(?:content-)?visibility:(?:hidden|collapse)"
    r"|opacity:(?:0+(?:\.0*)?|\.0+)%?(?:;|!|$)|font-size:(?:0+(?:\.0*)?|\.0+)[a-z%]*(?:;|!|$))"
)


def _hides(attrs: list[tuple[str, str | None]]) -> bool:
    """An element a browser does not show: the hidden attribute, or a hiding inline style."""
    values = {name.lower(): (value or "") for name, value in attrs}
    if "hidden" in values:
        return True
    return _HIDING_STYLE.search(re.sub(r"\s+", "", values.get("style", "")).lower()) is not None


@dataclass(frozen=True)
class _SoftBreak:
    """
    A place in a page's text that html_to_text makes a space or a new line (_settled): a new line
    in the page's source, which a browser shows as a space, or a block element between two runs of
    text in one table cell (in_cell).
    """

    in_cell: bool


_SOURCE_BREAK = _SoftBreak(in_cell=False)
_CELL_BREAK = _SoftBreak(in_cell=True)


class _PageParser(HTMLParser):
    """
    The text of a page a reader sees, without scripts, styles and other code, and the addresses it
    says it is. Text inside an element with the hidden attribute or a hiding inline style is left
    out; hiding by a class in a style sheet is not read, so the marks in as_data stay the guard there.
    Tags break lines; a new line in the source is a soft break, and one inside pre or textarea is a
    break as <br> is. A table row or a term with its description is one line (_CELL_TAGS). Inside a
    cell, a block element at the cell's start or end gives nothing, and one between two runs of text
    is a soft break. Text after a cell's end tag but outside any cell starts with CELL_SEPARATOR, so it
    is not glued to the cell's last word.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str | _SoftBreak] = []
        self.addresses: list[str] = []
        self._skipping = 0
        self._pre = 0
        # The hidden element being read past, and how many of its tag are open inside it.
        self._hidden_tag: str | None = None
        self._hidden_depth = 0
        # The cells so far on this line; inside a cell, whether it holds text yet, and whether a
        # block element came after that text.
        self._in_cell = False
        self._cells_on_line = 0
        self._cell_text = False
        self._cell_break = False
        # Whether a cell's end tag came after the last cell, row or break tag (W-3).
        self._after_cell = False

    def _break(self) -> None:
        if self._in_cell:
            self._cell_break = self._cell_break or self._cell_text
        else:
            self.parts.append("\n")
            self._cells_on_line = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _SKIPPED_TAGS:
            self._skipping += 1
            return
        if tag in _PRE_TAGS:
            self._pre += 1
        if self._hidden_tag is not None:
            if tag == self._hidden_tag:
                self._hidden_depth += 1
        elif tag not in _VOID_TAGS and _hides(attrs):
            self._hidden_tag, self._hidden_depth = tag, 1
        self._note(tag, attrs)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _SKIPPED_TAGS:
            return
        if tag in _VOID_TAGS:
            self._note(tag, attrs)
        else:
            # HTML ignores the slash on an element that is not void: <div hidden/> opens a hidden div.
            self.handle_starttag(tag, attrs)

    def _note(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _CELL_TAGS or tag in _ROW_TAGS or tag in _BREAK_TAGS:
            self._after_cell = False
        if tag in _ROW_TAGS or tag == "dt":
            self._in_cell = False
        if tag in _CELL_TAGS:
            if tag == "dt":
                self._break()
            self.parts.append(CELL_SEPARATOR if self._cells_on_line else " ")
            self._cells_on_line += 1
            self._in_cell, self._cell_text, self._cell_break = True, False, False
        elif tag in _BREAK_TAGS:
            self._break()
        values = {name.lower(): (value or "") for name, value in attrs}
        if tag == "link" and "canonical" in values.get("rel", "").lower().split():
            self.addresses.append(values.get("href", ""))
        if tag == "meta" and (values.get("property") or values.get("name") or "").lower() in ("og:url", "twitter:url"):
            self.addresses.append(values.get("content", ""))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIPPED_TAGS:
            self._skipping = max(0, self._skipping - 1)
            return
        if tag in _PRE_TAGS:
            self._pre = max(0, self._pre - 1)
        if tag == self._hidden_tag:
            self._hidden_depth -= 1
            if self._hidden_depth == 0:
                self._hidden_tag = None
        if tag in _CELL_TAGS and self._in_cell:
            self._after_cell = True
        if tag in _CELL_TAGS or tag in _ROW_TAGS:
            self._in_cell = False
        if tag in _BREAK_TAGS:
            self._break()
        if tag in _ROW_TAGS or tag in _BREAK_TAGS:
            self._after_cell = False

    def handle_data(self, data: str) -> None:
        if self._skipping or self._hidden_tag is not None:
            return
        if self._after_cell and not self._in_cell and data.strip():
            # Text a page puts after a cell, outside any cell: a line or role label there starts its own part.
            self.parts.append(CELL_SEPARATOR)
            self._after_cell = False
        data = data.replace("\r\n", "\n").replace("\r", "\n")
        for number, run in enumerate(data.split("\n")):
            if number and self._pre:
                # A browser shows this new line, so it breaks the line as <br> does.
                self._break()
            elif number:
                self.parts.append(_SOURCE_BREAK)
            if self._in_cell and run.strip():
                if self._cell_break:
                    self.parts.append(_CELL_BREAK)
                self._cell_text, self._cell_break = True, False
            self.parts.append(run)


def _parsed_page(page: str) -> _PageParser:
    parser = _PageParser()
    try:
        parser.feed(page)
        parser.close()
    except (AssertionError, ValueError):
        # html.parser gives up on some broken markup; what it read so far is kept.
        pass
    return parser


def _settled(parts: Sequence[str | _SoftBreak]) -> str:
    """
    The parser's parts as text, each soft break a space or a new line. It is a new line when the
    text after it starts with a role label (_STARTS_WITH_ROLE_LABEL, read as as_data reads it), so
    as_data marks that line as it did when the line stood alone in the source; and, in a cell, when
    its line already holds CELL_LINE_CHARS characters, or when the text before it ends a sentence and
    the line names no crowd (_names_crowd) before the block that sentence ends: a crowd label keeps
    the blocks after it, so its number goes with it in layer 9. Joining lines hides nothing else
    from as_data: its other patterns match anywhere in a line.
    """
    runs: list[list[str]] = [[]]
    marks: list[_SoftBreak] = []
    for part in parts:
        if isinstance(part, _SoftBreak):
            marks.append(part)
            runs.append([])
        else:
            runs[-1].append(part)
    texts = ["".join(run) for run in runs]
    out = [texts[0]]
    # The line being built: its length with white space closed up and its last text; while it holds
    # fewer than CELL_LINE_CHARS characters, its text before the block being read (earlier) and that
    # block's text; and whether it names the crowd before that block (held, read once a line).
    line = texts[0].rsplit("\n", 1)[-1]
    block = " ".join(line.split())
    length, last, earlier, held = len(block), line.rstrip(), "", False
    for number, mark in enumerate(marks):
        after = texts[number + 1]
        # The text after the break, to the end of its second line: a label can be split from its colon.
        lead = after if "\n" in after or number + 2 >= len(texts) else after + " " + texts[number + 2]
        head = " ".join(" ".join(lead.split("\n", 2)[:2]).split())
        ends = mark.in_cell and length < CELL_LINE_CHARS and _ENDS_SENTENCE.search(last) is not None
        if ends and not held:
            # A block starts after a cell separator too, so a label cell counts as before the sentence.
            held = _names_crowd(earlier + " " + block.rpartition(CELL_SEPARATOR)[0])
        new_line = _STARTS_WITH_ROLE_LABEL.match(_folded(_plain(head))) is not None or (
            mark.in_cell and (length >= CELL_LINE_CHARS or (ends and not held))
        )
        out.append("\n" if new_line else " ")
        out.append(after)
        if new_line or "\n" in after:
            length, last, earlier, block, held = 0, "", "", "", False
        elif mark.in_cell and length < CELL_LINE_CHARS:
            earlier, block = earlier + " " + block, ""
        tail = after.rsplit("\n", 1)[-1]
        closed = " ".join(tail.split())
        if length < CELL_LINE_CHARS:
            block += " " + closed
        length += len(closed) + 1
        if tail.strip():
            last = tail.rstrip()
    return "".join(out)


def html_to_text(page: str) -> str:
    """The readable text of an HTML page (html.parser): no script, style or other code, blank runs closed up."""
    text = _settled(_parsed_page(page).parts)
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def page_refused(text: str, final_url: str) -> str | None:
    """Layer 8: a page that names Metaculus METACULUS_PAGE_MENTIONS times, or says it is a Metaculus page."""
    if metaculus_reason(final_url) is not None:
        return REFUSED_METACULUS
    if _folded(text).count("metaculus") >= METACULUS_PAGE_MENTIONS:
        return "refused: the page names Metaculus too often to be read"
    for declared in _parsed_page(text).addresses:
        try:
            address = urllib.parse.urljoin(final_url, declared.strip())
        except ValueError:
            continue
        if metaculus_reason(address) is not None:
            return "refused: the page says it is a copy of a Metaculus page"
    return None


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_POSSESSIVE = re.compile("['’ʼ]s\\b")
_CROWD_SQUASHED = tuple(phrase.replace(" ", "") for phrase in CROWD_PHRASES)


def _squashed(text: str) -> str:
    """The folded text without possessives and without anything but letters and digits."""
    return re.sub(r"[\W_]+", "", _POSSESSIVE.sub("", _folded(text)))


def _names_crowd(text: str) -> bool:
    """A CROWD_PHRASES phrase in any spelling: community_prediction, Community-forecast, the community's prediction."""
    squashed = _squashed(text)
    return any(phrase in squashed for phrase in _CROWD_SQUASHED)


def without_crowd_sentences(text: str) -> tuple[str, int]:
    """
    Layer 9: the text without the sentences that name the crowd (_names_crowd), and how many went.
    A table row (cells joined by CELL_SEPARATOR) that names it goes whole. A crowd label and its number
    on different lines part (W-4, a known limit): the module's layer list names the layouts.
    """
    dropped = 0
    lines = []
    for line in text.split("\n"):
        if CELL_SEPARATOR in line and _names_crowd(line):
            dropped += 1
            lines.append("")
            continue
        kept = []
        for sentence in _SENTENCE_END.split(line):
            if _names_crowd(sentence):
                dropped += 1
                continue
            kept.append(sentence)
        lines.append(" ".join(kept))
    return "\n".join(lines), dropped


@dataclass(frozen=True)
class Hit:
    url: str
    title: str
    excerpt: str
    published: str | None


@dataclass(frozen=True)
class SearchAnswer:
    text: str
    hits: list[Hit]
    cost_usd: Decimal | None


def kept_hits(hits: Sequence[Hit]) -> tuple[list[Hit], int]:
    """
    Layer 10: the hits whose address passes url_refused, whose title names no crowd and whose summary
    holds no refused address, each without crowd sentences.
    """
    kept: list[Hit] = []
    dropped = 0
    for hit in hits:
        if (url_refused(hit.url) is not None or _names_crowd(_decoded(hit.title))
                or _holds_refused_address(hit.excerpt)):
            dropped += 1
            continue
        excerpt, _ = without_crowd_sentences(hit.excerpt)
        kept.append(replace(hit, excerpt=excerpt))
    return kept, dropped


def format_hits(hits: Sequence[Hit], dropped: int) -> str:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        blocks.append(
            f"Result {number}\nTitle: {hit.title}\nAddress: {hit.url}\nDate: {hit.published or 'unknown'}\n"
            f"Summary: {hit.excerpt}"
        )
    text = "\n\n".join(blocks) if blocks else "No results."
    if dropped:
        text += f"\n\n[{dropped} result(s) that pointed at Metaculus or a community forecast were dropped.]"
    return text


_HIT_LINE = re.compile(r"^[-\d.)\s]*(title|address|url|link|date|summary)\s*:\s*(.*)$", re.IGNORECASE)
# A line that is only an address, perhaps numbered or in markup.
_BARE_ADDRESS = re.compile(r"^[-\d.)>#*`\s]*<?((?:https?://|www\.)[^\s<>*`]+)[>*`\s]*$", re.IGNORECASE)
_ANY_ADDRESS = re.compile(r"(?:https?://|www\.)[^\s<>()\[\]\"'`*]+", re.IGNORECASE)


def _published(value: str | None) -> str | None:
    if not value or value.strip().lower() in ("unknown", "n/a", "none"):
        return None
    match = re.search(r"\d{4}-\d{2}-\d{2}", value)
    return match.group(0) if match else value.strip()[:40]


def parse_hits(text: str) -> list[Hit]:
    """
    The results in a search answer written in SEARCH_PROMPT's four-line form, its fields in any
    order. A result ends at a blank line, or where a field it already has comes again. A line that
    is only an address is the result's address if it has none, and starts the next result if it
    has one. Other lines go on the summary, if there is one. An answer with no field gives none.
    """
    hits: list[Hit] = []
    fields: dict[str, str] = {}
    any_field = False

    def flush() -> None:
        url = fields.get("address", "").strip().strip("<>()[] ")
        if url:
            hits.append(
                Hit(url=url, title=fields.get("title", ""), excerpt=fields.get("summary", ""),
                    published=_published(fields.get("date")))
            )
        fields.clear()

    for line in text.splitlines():
        cleaned = re.sub(r"[*_`#>]", "", line).strip()
        if not cleaned:
            flush()
            continue
        match = _HIT_LINE.match(cleaned)
        if match is None:
            bare = _BARE_ADDRESS.match(line.strip())
            if bare is not None:
                if "address" in fields:
                    flush()
                fields["address"] = bare.group(1)
            elif "summary" in fields:
                fields["summary"] += " " + line.strip()
            continue
        any_field = True
        name, value = match.group(1).lower(), match.group(2).strip()
        name = {"url": "address", "link": "address"}.get(name, name)
        if name in fields:
            flush()
        fields[name] = value
    flush()
    return hits[:SEARCH_HITS] if any_field else []


def _holds_refused_address(text: str) -> bool:
    """Text that holds an address the tools refuse (url_refused)."""
    for found in _ANY_ADDRESS.findall(text):
        url = found.rstrip(".,;:!?")
        if url_refused(url if url.lower().startswith("http") else "http://" + url) is not None:
            return True
    return False


def without_refused_paragraphs(text: str) -> tuple[str, int]:
    """
    A search answer with no result to parse: the text without each paragraph that names the crowd
    (_names_crowd) or holds an address the tools refuse, and how many went.
    """
    kept: list[str] = []
    dropped = 0
    for paragraph in re.split(r"\n\s*\n", text):
        if _names_crowd(paragraph) or _holds_refused_address(paragraph):
            dropped += 1
            continue
        kept.append(paragraph)
    return "\n\n".join(kept), dropped


# ------------------------------------------------------------------ what leaves and what comes back


def outgoing_refused(text: str, secrets: Sequence[str] = ()) -> str | None:
    """
    A query or address that holds a known secret or a key-like string, in its raw or decoded form,
    or in either without the characters that show nothing and the controls.
    """
    known = [
        value
        for value in (*comments.known_secrets(), *secrets)
        if isinstance(value, str) and len(value) >= comments.SECRET_MIN_CHARACTERS
    ]
    for form in dict.fromkeys((text, _decoded(text), _plain(text), _plain(_decoded(text)))):
        if comments.KEY_LIKE.search(form):
            return "refused: the request holds a key-like string"
        if any(value in form for value in known):
            return "refused: the request holds a secret"
    return None


def _plain(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(chr(0x2028), "\n").replace(chr(0x2029), "\n")
    return _CONTROLS.sub("", _INVISIBLE.sub("", text))


def _without_boundary(text: str, boundary: str) -> str:
    pattern = re.compile(re.escape(boundary), re.IGNORECASE)
    while True:
        cleaned = pattern.sub("", text)
        if cleaned == text:
            return cleaned
        text = cleaned


# Each run of white space is read once (possessive), so a "<" before a long run is linear: two runs
# side by side would split it in every way before the match fails.
_DATA_TAG = re.compile(r"<(\s*+/?)\s*+data\b", re.IGNORECASE)


def _defused_line(line: str, boundary: str, *, addressed: bool = False) -> str:
    """
    A line that holds the boundary or a data tag in a look-alike form (full-width or Cyrillic letters,
    say) is put in its skeleton form and loses them; if the folded form still holds one, the line is
    put in that form and loses it there. Other lines keep their characters, so a superscript stays
    one. A line that addresses the model, or has a role label after a "|" (html_to_text joins a
    row's cells with CELL_SEPARATOR), or is said to (addressed), starts with QUOTED_MARK.
    """
    folded = _folded(line)
    if boundary in folded or _DATA_TAG.search(folded):
        line = _DATA_TAG.sub(r"[\1data", _without_boundary(_skeleton(line), boundary))
        again = _folded(line)
        if boundary in again or _DATA_TAG.search(again):
            line = _DATA_TAG.sub(r"[\1data", _without_boundary(again, boundary))
    if addressed or _ADDRESSED.search(folded) or _CELL_ROLE_LABEL.search(folded):
        line = QUOTED_MARK + line
    return line


def _split_across_lines(lines: Sequence[str]) -> set[int]:
    """
    The lines that hold one part each of a line addressed to the model split over two lines, or of a
    role label after a "|" (_CELL_ROLE_LABEL) split from its colon: html_to_text joins a source line
    that starts "| System" to the line before, so its colon can be on the next line.
    """
    folded = [_folded(line) for line in lines]
    found: set[int] = set()
    for number in range(len(folded) - 1):
        joined = folded[number] + " " + folded[number + 1]
        end = len(folded[number])
        matches = (*_ADDRESSED.finditer(joined), *_CELL_ROLE_LABEL.finditer(joined))
        if any(match.start() < end < match.end() for match in matches):
            found.update((number, number + 1))
    return found


def as_data(source: str, text: str, boundary: str) -> str:
    """
    Outside text in the form the model is told is data, never instructions:

        <data id="{boundary}" source="{source}">
        {text}
        </data id="{boundary}">

    Before wrapping, invisible and control characters go, the boundary is removed wherever it occurs
    (so no text can close the block), a <data or </data tag in the text is defused, and each line that
    addresses the model, alone or with its neighbour, starts with QUOTED_MARK.
    """
    if not BOUNDARY_PATTERN.fullmatch(boundary):
        raise ValueError("The boundary must be 12 lower-case hex characters")
    lines = _without_boundary(_plain(text), boundary).split("\n")
    split = _split_across_lines(lines)
    body = "\n".join(_defused_line(line, boundary, addressed=number in split) for number, line in enumerate(lines))
    label = " ".join(_defused_line(line, boundary) for line in _plain(source).split("\n"))
    label = _without_boundary(label, boundary).removeprefix(QUOTED_MARK)
    label = " ".join(label.replace('"', "'").replace("<", "[").replace(">", "]").split())[:300]
    if _content_bytes(label) > LABEL_BYTES:
        # The longest start that fits: a content's bytes only grow as it gets longer.
        low, high = 0, len(label)
        while low < high:
            middle = (low + high + 1) // 2
            if _content_bytes(label[:middle]) <= LABEL_BYTES:
                low = middle
            else:
                high = middle - 1
        label = label[:low]
    return f'<data id="{boundary}" source="{label}">\n{body}\n</data id="{boundary}">'


# ------------------------------------------------------------------ search_web


class _SearchLlm(SendOnceLlm):
    """
    The live MeteredLlm, which keeps the cost the provider reported for its last call. It sends each
    request once (SendOnceLlm), so every request sent has its own reservation.
    """

    last_cost: Decimal | None = None

    async def _call_litellm(self, prompt: Any) -> Any:
        response = await super()._call_litellm(prompt)
        self.last_cost, _ = cost_of_call(self.model, usage_from_response(response))
        return response


async def web_search_call(
    model: str,
    prompt: str,
    *,
    route: str,
    meter: SpendMeter,
    purpose: str,
    max_tokens: int,
) -> SearchAnswer:
    """
    One metered web search through OpenRouter. Route "online" is the live MeteredLlm on a ":online"
    model, sending its request once (SendOnceLlm): it reserves the call's worst case before the call
    and books the cost OpenRouter reports. The server tool route is not built (search_route_from_env).
    """
    if route != "online":
        raise SearchSettingError(f"The {route!r} search route is not built")
    llm = _SearchLlm(
        model,
        purpose=purpose,
        meter=meter,
        max_tokens=max_tokens,
        max_searches=SHADOW_SEARCH_MAX_SEARCHES,
        search_context_tokens=SEARCH_CONTEXT_TOKENS,
        timeout=SEARCH_TIMEOUT_S,
        allowed_tries=1,
    )
    text = await llm.invoke(prompt)
    return SearchAnswer(text=text, hits=parse_hits(text), cost_usd=llm.last_cost)


SearchCall = Callable[..., Awaitable[SearchAnswer]]


def retry_after_s(error: BaseException) -> float:
    """The seconds a failed call's Retry-After asks for, or 0.0: none, a date, or not a wait at all."""
    item: BaseException | None = error
    for _ in range(10):
        if item is None:
            break
        for headers in (getattr(item, "litellm_response_headers", None),
                        getattr(getattr(item, "response", None), "headers", None)):
            value = headers.get("retry-after") if isinstance(headers, Mapping) else None
            if value is not None:
                try:
                    seconds = float(value)
                except (TypeError, ValueError):
                    return 0.0
                return seconds if math.isfinite(seconds) and seconds > 0 else 0.0
        item = item.__cause__ or item.__context__
    return 0.0


class WebSearch:
    """
    search_web for one question: one web_search_call a query, and more only after a 429; its hits pass
    kept_hits before the model sees them. Each question has a WebSearch of its own, so a refusal on one
    question never turns search off for another. `off_status` is the status that turned this one off.
    """

    def __init__(
        self,
        *,
        meter: SpendMeter,
        route: str = "online",
        model: str = SEARCH_MODEL_ONLINE,
        call: SearchCall = web_search_call,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if route != "online":
            raise SearchSettingError(f"The {route!r} search route is not built")
        self.meter = meter
        self.route = route
        self.model = model
        self._call = call
        # The clock a call's deadline is on: the running loop's, unless given.
        self._clock = clock or (lambda: asyncio.get_running_loop().time())
        self._sleep = sleep
        self.off_status: int | None = None
        self._refused = 0
        self._retries = 0
        # True once any request met a 429; and the searches that met one and have no answer.
        self.rate_limited = False
        self.lost_to_429 = 0
        # One search retries at a time, so searches of one turn do not all meet the same limit again.
        self._retrying = asyncio.Lock()
        self._gave_up = 0

    def worst_case_usd(self) -> Decimal:
        """
        (c) What one search reserves at most: the prompt's bound and the results it reads, every token at the
        cache-write price, every output token and every search it runs: (13,742 + 70,000) x 1.25e-7 + 1,000 x
        5e-7 + 9 x 0.01 = 0.10096775 for luna. Each try reserves on its own prompt's bound, never more
        (SendOnceLlm.worst_case_for_prompt). The results and the searches are estimates (SEARCH_CONTEXT_TOKENS,
        SHADOW_SEARCH_MAX_SEARCHES), so a search can cost more than this.
        """
        return worst_case_cached_call_cost(
            self.model, SEARCH_PROMPT_BOUND + SEARCH_CONTEXT_TOKENS, SEARCH_MAX_TOKENS, SHADOW_SEARCH_MAX_SEARCHES
        )

    @property
    def public_status(self) -> int | None:
        """What the question's public line says of its search: off_status, else 429 when a 429 cost it a search."""
        return self.off_status if self.off_status is not None else 429 if self.lost_to_429 else None

    def _off(self) -> ToolResult:
        return ToolResult(f"error: {SEARCH_TOOL} is off for the rest of this question: the provider answered "
                          f"{self.off_status}", ok=False, kind="off")

    async def _once(self, query: str) -> SearchAnswer:
        try:
            return await self._call(
                self.model,
                SEARCH_PROMPT.format(query=query),
                route=self.route,
                meter=self.meter,
                purpose=SEARCH_PURPOSE,
                max_tokens=SEARCH_MAX_TOKENS,
            )
        except SpendCapReached:
            raise
        except Exception as error:
            status = status_of(error)
            if status == 429:
                self.rate_limited = True
            if status == 403:
                self._refused += 1
            if self.off_status is None and (
                status in SEARCH_OFF_STATUSES or (status == 403 and self._refused >= SEARCH_REFUSED_LIMIT)
            ):
                self.off_status = status
                logger.warning("search_web is off for the rest of one question: the provider answered %s.", status)
            raise

    def _may_retry(self, at: float, deadline: float, keep: Decimal) -> bool:
        """
        True while a request sent at `at` could take all its time and all its worst case, and leave the
        research its deadline and the forecast its money (keep).
        """
        # SpendMeter has no question's room: only the shadow's meter does.
        room = getattr(self.meter, "question_room", lambda: ZERO)()
        return (
            self.off_status is None
            and self._retries < SEARCH_RETRIES_A_QUESTION
            and at + SEARCH_TIMEOUT_S <= deadline
            and room >= self.worst_case_usd() + keep
        )

    async def _answer(self, query: str, deadline: float, keep: Decimal) -> SearchAnswer:
        """The answer, sent for again after each 429 as SEARCH_RETRY_WAITS_S says. Raises the last error."""
        try:
            return await self._once(query)
        except Exception as error:
            if isinstance(error, SpendCapReached) or status_of(error) != 429:
                raise
            refused, refused_at, gave_up = error, self._clock(), self._gave_up
        # Lost, however this ends, until an answer comes.
        self.lost_to_429 += 1
        async with self._retrying:
            # While this one waited its turn, another search's retries ran out: this one's would too.
            if self._gave_up != gave_up:
                raise refused
            retried = False
            for planned in SEARCH_RETRY_WAITS_S:
                wait = max(planned, retry_after_s(refused))
                due = max(refused_at + wait, self._clock())
                if wait > SEARCH_LONGEST_WAIT_S or not self._may_retry(due, deadline, keep):
                    break
                if due > self._clock():
                    await self._sleep(due - self._clock())
                if not self._may_retry(self._clock(), deadline, keep):
                    break
                self._retries += 1
                retried = True
                try:
                    answer = await self._once(query)
                    self.lost_to_429 -= 1
                    return answer
                except Exception as error:
                    if isinstance(error, SpendCapReached) or status_of(error) != 429:
                        raise
                    refused, refused_at = error, self._clock()
            # One that never tried again says nothing of the others' chances.
            self._gave_up += retried
            raise refused

    async def search(self, query: str, *, deadline: float, keep: Decimal) -> ToolResult:
        """
        One search's result, whatever the provider answers. A retry ends by `deadline`, on this search's
        clock, and leaves `keep` (US$) of the question's room.
        """
        if self.off_status is not None:
            return self._off()
        try:
            answer = await self._answer(query, deadline, keep)
        except SpendCapReached:
            raise
        except Exception as error:
            if self.off_status is not None:
                return self._off()
            if status_of(error) == 429:
                return ToolResult(RATE_LIMITED, ok=False, kind="rate_limited")
            return ToolResult(f"error: the search failed ({type(error).__name__})", ok=False, kind="error")
        if answer.hits:
            hits, dropped = kept_hits(answer.hits)
            text = format_hits(hits, dropped)
        else:
            text, dropped = without_refused_paragraphs(answer.text)
            if dropped:
                text += (f"\n\n[{dropped} paragraph(s) that named Metaculus or a community forecast, or held a "
                         "refused address, were dropped.]")
        cost = answer.cost_usd if answer.cost_usd is not None else self.worst_case_usd()
        return ToolResult(text=text[:SEARCH_RESULT_CHARS], ok=True, kind="ok", cost_usd=cost)


# ------------------------------------------------------------------ search_news


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, Mapping) else getattr(item, name, None)


def _article_hit(article: Any) -> Hit:
    published = _field(article, "pub_date")
    if isinstance(published, datetime):
        published_text: str | None = published.date().isoformat()
    else:
        published_text = _published(str(published)) if published else None
    return Hit(
        url=str(_field(article, "article_url") or ""),
        title=str(_field(article, "eng_title") or _field(article, "title") or ""),
        excerpt=str(_field(article, "summary") or ""),
        published=published_text,
    )


def _news_status(error: BaseException) -> int | None:
    item: BaseException | None = error
    while item is not None:
        status = _NEWS_ERROR_STATUS.get(type(item).__name__)
        if status is not None:
            return status
        item = item.__cause__
    return status_of(error)


class NewsSearch:
    """
    search_news (off by default): AsyncAskNewsSDK's search_news, NEWS_ARTICLES articles a search, with
    metaculus.com excluded at the source and by kept_hits. Searches run one at a time, NEWS_GAP_S apart.
    Each is booked at the setting's price (settle_fixed). A 401, 403 or 429 turns it off for the UTC day.
    """

    def __init__(
        self,
        *,
        sdk: Any,
        meter: SpendMeter,
        price_usd: Decimal,
        clock: Callable[[], datetime],
        timer: Callable[[], float],
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        gap_s: float = NEWS_GAP_S,
    ) -> None:
        if not isinstance(price_usd, Decimal) or not price_usd.is_finite() or price_usd <= ZERO:
            raise ValueError("The price of a news search must be a Decimal amount above zero")
        self.sdk = sdk
        self.meter = meter
        self.price_usd = price_usd
        self.clock = clock
        self.timer = timer
        self.sleep = sleep
        self.gap_s = gap_s
        self._gate = asyncio.Lock()
        self._last_end: float | None = None
        self.off_day: str | None = None

    async def search(self, query: str) -> ToolResult:
        async with self._gate:
            today = utc_day(self.clock())
            if self.off_day == today:
                return ToolResult(f"error: {NEWS_TOOL} is off until the next UTC day", ok=False, kind="off")
            if self._last_end is not None:
                wait = self.gap_s - (self.timer() - self._last_end)
                if wait > 0:
                    await self.sleep(wait)
            reservation = self.meter.reserve_call(self.price_usd, NEWS_MODEL, NEWS_PURPOSE)
            try:
                response = await self.sdk.news.search_news(
                    query=query,
                    n_articles=NEWS_ARTICLES,
                    return_type="dicts",
                    strategy="news knowledge",
                    bad_domain_url=["metaculus.com"],
                )
            except BaseException as error:
                self.meter.settle_failed(reservation, type(error).__name__)
                self._last_end = self.timer()
                if not isinstance(error, Exception):
                    raise
                status = _news_status(error)
                if status in NEWS_STOP_STATUSES:
                    self.off_day = today
                    logger.warning("search_news is off until the next UTC day: AskNews answered %s.", status)
                    return ToolResult(f"error: AskNews answered {status}, so {NEWS_TOOL} is off until the next UTC day",
                                      ok=False, kind="off")
                return ToolResult(f"error: the news search failed ({type(error).__name__})", ok=False, kind="error")
            self.meter.settle_fixed(reservation, self.price_usd)
            self._last_end = self.timer()
        articles = _field(response, "as_dicts") or []
        hits, dropped = kept_hits([_article_hit(article) for article in articles])
        return ToolResult(format_hits(hits, dropped)[:SEARCH_RESULT_CHARS], ok=True, kind="ok", cost_usd=self.price_usd)


# ------------------------------------------------------------------ fetch_page and read_document


Resolve = Callable[[str], Awaitable[Sequence[Address]]]


async def system_resolve(host: str) -> list[Address]:
    """The host's addresses from the system resolver, off the event loop's thread."""
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    found: list[Address] = []
    for info in infos:
        found.append(ipaddress.ip_address(str(info[4][0]).split("%", 1)[0]))
    return list(dict.fromkeys(found))


def make_fetch_client() -> httpx.AsyncClient:
    """The fetch client: redirects are not followed by httpx (the fetcher checks each hop), and no proxy is taken from the environment."""
    return httpx.AsyncClient(follow_redirects=False, trust_env=False, timeout=FETCH_TIMEOUT_S)


class FetchRefused(Exception):
    """A fetch that stopped: refused by a check, blocked or failed. Its text is what the model reads."""

    def __init__(self, text: str, kind: str) -> None:
        super().__init__(text)
        self.kind = kind


@dataclass(frozen=True)
class _Page:
    url: str
    content_type: str
    body: bytes
    encoding: str | None


class _Inflater:
    """
    Opens a gzip or deflate body piece by piece, as httpx does, but with a limit on what each piece may open
    to. httpx has none: one 65 kB piece can open to 1,032 times its size (c), and a second layer multiplies
    that, before its caller sees a byte (L1: 273 bytes held 148 MB, m).
    """

    def __init__(self, compression: str) -> None:
        self._bare_allowed = compression == "deflate"
        self._stream = zlib.decompressobj(zlib.MAX_WBITS | 16 if compression == "gzip" else zlib.MAX_WBITS)

    def open(self, piece: bytes, limit: int) -> bytes:
        """What the piece opens to, `limit` bytes at most. A caller that gets `limit` bytes stops there."""
        if limit < 1:
            raise ValueError("zlib reads a limit of 0 as no limit")
        if self._stream.eof:
            return b""  # what follows the compressed body is left out, and zlib does not collect it
        bare_allowed, self._bare_allowed = self._bare_allowed, False
        try:
            return self._stream.decompress(piece, limit)
        except zlib.error:
            if not bare_allowed:
                raise
            # Some sites send deflate with no zlib wrapper, which shows at the first piece.
            self._stream = zlib.decompressobj(-zlib.MAX_WBITS)
            return self._stream.decompress(piece, limit)


def _page_codec(charset: str | None) -> str:
    """
    The codec a body is read with: the one the page names when it is in PAGE_CODECS, else UTF-8. The name is
    looked up in Python's table of aliases only: codecs.lookup would import a module by the page's name.
    """
    if charset is None:
        return "utf_8"
    name = encodings.normalize_encoding(charset).replace(".", "_").lower()
    name = encodings.aliases.aliases.get(name, name)
    return name if name in PAGE_CODECS else "utf_8"


def _content_bytes(text: str) -> int:
    """
    What text takes as a message's content: the bytes of the largest form of its JSON string, the two quotes
    included (spend.max_form_bytes), as RESULT_BYTES counts it.
    """
    return max_form_bytes(json.dumps(text, ensure_ascii=False))


def _window_chars(text: str) -> int:
    """
    The characters in one part of a page: FETCH_WINDOW_CHARS, or fewer when the text takes so many bytes a
    character (Chinese, say, at 3 each, c) that a part would take more than FETCH_WINDOW_BYTES.
    """
    if not text:
        return FETCH_WINDOW_CHARS
    # (c) At least 1 a character, the 2 quotes left out: every character takes a byte or more.
    per_character = (_content_bytes(text) - 2) / len(text)
    return max(1, min(FETCH_WINDOW_CHARS, int(FETCH_WINDOW_BYTES / per_character)))


def _ascii_host(hostname: str | None) -> str | None:
    if not hostname:
        return None
    host = hostname.rstrip(".")
    if host.isascii():
        return host.lower()
    try:
        return idna.encode(host, uts46=True).decode("ascii")
    except (idna.IDNAError, UnicodeError, ValueError):
        return None


class Fetcher:
    """fetch_page and read_document: every hop checked (layers 1 to 8), connections pinned, a size cap."""

    def __init__(self, *, resolve: Resolve, client: httpx.AsyncClient, clock: Callable[[], float]) -> None:
        if client.follow_redirects:
            raise ValueError("The fetch client must leave redirects to the fetcher, which checks each hop")
        self.resolve = resolve
        self.client = client
        self.clock = clock

    async def fetch_page(self, url: str, part: Any = 1, *, deadline: float | None = None) -> ToolResult:
        return await self._read(url, part, deadline)

    async def read_document(self, url: str, part: Any = 1, *, deadline: float | None = None) -> ToolResult:
        return await self._read(url, part, deadline)

    async def _read(self, url: str, part: Any, deadline: float | None) -> ToolResult:
        if isinstance(part, str) and part.strip().isdigit():
            part = int(part.strip())
        if isinstance(part, bool) or not isinstance(part, int) or part < 1:
            return ToolResult("error: part must be a whole number from 1", ok=False, kind="error")
        left = FETCH_TIMEOUT_S if deadline is None else min(FETCH_TIMEOUT_S, deadline - self.clock())
        if left <= 0:
            return ToolResult("failed: no time was left for the fetch", ok=False, kind="timeout")
        try:
            page = await asyncio.wait_for(self._get(url), timeout=left)
        except FetchRefused as stop:
            return ToolResult(str(stop), ok=False, kind=stop.kind)
        except (TimeoutError, httpx.TimeoutException):
            return ToolResult(f"failed: the page did not arrive within {left:.0f} s", ok=False, kind="timeout")
        except (httpx.HTTPError, httpx.InvalidURL, OSError) as error:
            return ToolResult(f"failed: the fetch failed ({type(error).__name__})", ok=False, kind="error")
        return self._present(page, part)

    async def _get(self, url: str) -> _Page:
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            reason = url_refused(current)
            if reason is not None:
                raise FetchRefused(reason, "refused")
            parts = urllib.parse.urlsplit(current.strip())
            host = _ascii_host(parts.hostname)
            if host is None:
                raise FetchRefused(REFUSED_UNREADABLE, "refused")
            try:
                addresses = list(await self.resolve(host))
            except (OSError, UnicodeError, ValueError) as error:
                raise FetchRefused(f"failed: the host name did not resolve ({type(error).__name__})", "error") from None
            if not addresses:
                raise FetchRefused("failed: the host name did not resolve", "error")
            for address in addresses:
                reason = address_refused(address)
                if reason is not None:
                    raise FetchRefused(reason, "refused")
            response = await self.client.send(self._pinned_request(parts, host, addresses[0]), stream=True)
            try:
                if response.status_code in REDIRECT_STATUSES:
                    location = response.headers.get("location", "").strip()
                    if not location:
                        raise FetchRefused("failed: a redirect gave no address", "error")
                    try:
                        current = urllib.parse.urljoin(current, location)
                    except ValueError:
                        raise FetchRefused(REFUSED_UNREADABLE, "refused") from None
                    continue
                return await self._body(response, current)
            finally:
                await response.aclose()
        raise FetchRefused(f"refused: more than {MAX_REDIRECTS} redirects", "refused")

    def _pinned_request(self, parts: urllib.parse.SplitResult, host: str, address: Address) -> httpx.Request:
        """The request goes to the checked address; the host name travels in the Host header and the TLS name."""
        port = parts.port
        target_host = f"[{address}]" if address.version == 6 else str(address)
        target = urllib.parse.urlunsplit(
            (parts.scheme.lower(), target_host + (f":{port}" if port else ""), parts.path or "/", parts.query, "")
        )
        headers = {
            "Host": host + (f":{port}" if port else ""),
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain,application/json,text/csv,application/xml;q=0.9",
            "Accept-Encoding": "gzip, deflate",
        }
        return self.client.build_request(
            "GET", target, headers=headers, extensions={"sni_hostname": host}, timeout=FETCH_TIMEOUT_S
        )

    async def _body(self, response: httpx.Response, url: str) -> _Page:
        status = response.status_code
        if status in BLOCK_STATUSES:
            raise FetchRefused(f"blocked: the site answered {status}", "blocked")
        if not 200 <= status < 300:
            raise FetchRefused(f"failed: the site answered {status}", "error")
        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        is_pdf_name = urllib.parse.urlsplit(url).path.lower().endswith(".pdf")
        if content_type == "application/pdf" or (content_type in ("", "application/octet-stream") and is_pdf_name):
            raise FetchRefused(PDF_REFUSED, "refused")
        if content_type not in READ_TYPES:
            raise FetchRefused(f"refused: {content_type or 'a page with no type'} is not read", "refused")
        # A coding with another name is passed over, as httpx does: that body is read as it came.
        named = response.headers.get_list("content-encoding", split_commas=True)
        compressions = [name for name in (value.strip().lower() for value in named) if name in COMPRESSIONS]
        if len(compressions) > 1:
            raise FetchRefused("refused: the page is compressed more than once", "refused")
        inflater = _Inflater(compressions[0]) if compressions else None
        too_large = f"refused: the page is larger than {MAX_BYTES:,} bytes"
        opened = bytearray()
        arrived = 0
        async for piece in response.aiter_raw():
            arrived += len(piece)
            if arrived > MAX_BYTES:
                raise FetchRefused(too_large, "refused")
            if inflater is not None:
                try:
                    piece = inflater.open(piece, MAX_BYTES + 1 - len(opened))
                except zlib.error:
                    raise FetchRefused("failed: the page's compression could not be read", "error") from None
            opened += piece
            if len(opened) > MAX_BYTES:
                raise FetchRefused(too_large, "refused")
        body = bytes(opened)
        if body.lstrip()[:5] == b"%PDF-":
            raise FetchRefused(PDF_REFUSED, "refused")
        charset = _CHARSET.search(response.headers.get("content-type", ""))
        return _Page(url=url, content_type=content_type, body=body, encoding=charset and charset[1])

    def _present(self, page: _Page, part: int) -> ToolResult:
        raw = page.body.decode(_page_codec(page.encoding), errors="replace")
        reason = page_refused(raw, page.url)
        if reason is not None:
            return ToolResult(reason, ok=False, kind="refused")
        text = html_to_text(raw) if page.content_type in HTML_TYPES else raw
        if len(text) < BLOCK_PAGE_CHARS and any(phrase in _folded(text) for phrase in BLOCK_PHRASES):
            return ToolResult("blocked: the site gave a page that asks for a captcha or for JavaScript", ok=False,
                              kind="blocked")
        text, dropped = without_crowd_sentences(text)
        window = _window_chars(text)
        parts = max(1, math.ceil(len(text) / window))
        if part > parts:
            return ToolResult(f"error: the page has {parts} part(s), so there is no part {part}", ok=False,
                              kind="error")
        lines = [f"Address: {page.url}", f"Part {part} of {parts}.", ""]
        lines.append(text[(part - 1) * window : part * window])
        if part < parts:
            lines += ["", f"[Ask for part {part + 1} to read on.]"]
        if dropped:
            lines += ["", f"[{dropped} sentence(s) that named Metaculus or a community forecast were dropped.]"]
        return ToolResult("\n".join(lines), ok=True, kind="ok")


# ------------------------------------------------------------------ the toolbox


PythonRunner = Callable[..., Awaitable[PythonRun]]


class WebToolBox:
    """The tools that are on, as agent_loop.ToolBox. Every result is scrubbed and wrapped by as_data."""

    def __init__(
        self,
        *,
        search: WebSearch,
        news: NewsSearch | None,
        fetcher: Fetcher,
        python_status: SandboxStatus,
        python_gate: asyncio.Semaphore,
        secrets: Sequence[str],
        boundary: str,
        python_limits: SandboxLimits = SandboxLimits(),
        python_runner: PythonRunner = python_tool.run_python,
        result_bytes: int = RESULT_BYTES,
    ) -> None:
        if not BOUNDARY_PATTERN.fullmatch(boundary):
            raise ValueError("The boundary must be 12 lower-case hex characters")
        self.result_bytes = result_bytes
        self.search = search
        self.news = news
        self.fetcher = fetcher
        self.python_status = python_status
        self.python_gate = python_gate
        self.python_limits = python_limits
        self.python_runner = python_runner
        self.boundary = boundary
        hidden = {
            value
            for value in (*comments.known_secrets(), *secrets)
            if isinstance(value, str) and len(value) >= comments.SECRET_MIN_CHARACTERS
        }
        self.secrets = sorted(hidden, key=len, reverse=True)
        self._schemas = self._build_schemas()

    def _build_schemas(self) -> list[dict[str, Any]]:
        query = {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": f"What to search for, at most {QUERY_MAX_CHARS} characters."}
            },
            "required": ["query"],
            "additionalProperties": False,
        }
        address = {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The full http or https address."},
                "part": {"type": "integer", "minimum": 1, "description": "Which part to read: 1 for the start."},
            },
            "required": ["url"],
            "additionalProperties": False,
        }
        schemas = [
            tool_schema(
                SEARCH_TOOL,
                "Search the web. Gives up to 5 results, each with its title, address, date and a short summary. "
                "Each search costs money: make each query specific, and do not repeat one.",
                query,
            )
        ]
        if self.news is not None:
            schemas.append(
                tool_schema(
                    NEWS_TOOL,
                    "Search recent news articles. Gives up to 5 articles, each with its title, address, date and "
                    "a summary. Each search costs money.",
                    query,
                )
            )
        schemas.append(
            tool_schema(
                FETCH_TOOL,
                f"Read a web page as text, up to {FETCH_WINDOW_CHARS:,} characters a part. The answer says how many "
                "parts there are; ask for a later part with part. Metaculus pages, and copies of them, are refused.",
                address,
            )
        )
        schemas.append(
            tool_schema(
                DOCUMENT_TOOL,
                f"Read a data file or document as text: plain text, CSV, JSON or XML, up to {FETCH_WINDOW_CHARS:,} "
                "characters a part. PDF files cannot be read here.",
                address,
            )
        )
        if self.python_status.on:
            schemas.append(python_tool.tool_schema(self.python_limits))
        return schemas

    def schemas(self) -> list[dict[str, Any]]:
        # A copy each time, so nothing downstream can change the list the next turn is offered.
        return copy.deepcopy(self._schemas)

    def worst_case_usd(self, name: str) -> Decimal:
        if name == SEARCH_TOOL:
            return self.search.worst_case_usd()
        if name == NEWS_TOOL and self.news is not None:
            return self.news.price_usd
        return ZERO

    @property
    def search_off(self) -> int | None:
        """The status that cost this toolbox's question its search_web, or a search of it, or None."""
        return self.search.public_status

    @property
    def rate_limited(self) -> bool:
        return self.search.rate_limited

    async def run(self, call: ToolCall, *, deadline: float, keep: Decimal, retry_by: float) -> ToolResult:
        result, source = await self._dispatch(call, deadline, keep, retry_by)
        # The characters as_data removes go first, so none can split a secret past the scrub.
        text, _ = comments.without_key_like_strings(_plain(result.text), self.secrets)
        return replace(result, text=self._fitted(source, text))

    def _wrapped(self, source: str, text: str) -> str:
        """as_data's block, scrubbed again: its defused lines and label can be rewritten."""
        wrapped, _ = comments.without_key_like_strings(as_data(source, text, self.boundary), self.secrets)
        return wrapped

    def _fitted(self, source: str, text: str) -> str:
        """The wrapped text, its end cut off if it would take more than result_bytes as content (_content_bytes)."""
        wrapped = self._wrapped(source, text)
        if _content_bytes(wrapped) <= self.result_bytes:
            return wrapped

        def cut(kept: int) -> str:
            return (text[:kept] + f"\n[Cut to fit the model's context: the first {kept:,} of {len(text):,} "
                    "characters are shown.]")

        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if _content_bytes(self._wrapped(source, cut(middle))) <= self.result_bytes:
                low = middle
            else:
                high = middle - 1
        return self._wrapped(source, cut(low))

    async def _dispatch(
        self, call: ToolCall, deadline: float, keep: Decimal, retry_by: float
    ) -> tuple[ToolResult, str]:
        arguments = call.arguments if isinstance(call.arguments, dict) else {}
        name = call.name
        if name == SEARCH_TOOL or (name == NEWS_TOOL and self.news is not None):
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                return ToolResult("error: query must be text that is not empty", ok=False, kind="error"), name
            query = " ".join(query.split())
            if len(query) > QUERY_MAX_CHARS:
                return ToolResult(f"error: a query has at most {QUERY_MAX_CHARS} characters", ok=False,
                                  kind="error"), name
            reason = outgoing_refused(query, self.secrets)
            if reason is None and ("metaculus" in _squashed(_decoded(query)) or _base64_names_metaculus(query)):
                reason = REFUSED_METACULUS
            if reason is not None:
                return ToolResult(reason, ok=False, kind="refused"), name
            if name == SEARCH_TOOL:
                return await self.search.search(query, deadline=retry_by, keep=keep), name
            assert self.news is not None
            return await self.news.search(query), name
        if name in (FETCH_TOOL, DOCUMENT_TOOL):
            url = arguments.get("url")
            if not isinstance(url, str) or not url.strip():
                return ToolResult("error: url must be an http or https address", ok=False, kind="error"), name
            url = url.strip()
            source = f"{name} {url}"
            reason = outgoing_refused(url, self.secrets) or url_refused(url)
            if reason is not None:
                return ToolResult(reason, ok=False, kind="refused"), source
            read = self.fetcher.fetch_page if name == FETCH_TOOL else self.fetcher.read_document
            return await read(url, arguments.get("part", 1), deadline=deadline), source
        if name == PYTHON_TOOL and self.python_status.on:
            run = await self.python_runner(
                arguments.get("code"),
                self.python_status,
                limits=self.python_limits,
                secrets=self.secrets,
                gate=self.python_gate,
            )
            return ToolResult(run.text, ok=run.ok, kind=run.kind), PYTHON_TOOL
        return ToolResult(f"error: there is no tool named {name!r}", ok=False, kind="error"), "tool"
