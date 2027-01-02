# Changes

The bot's significant updates, newest first, for its description: the
tournament rules ask that a bot's description include any significant
updates. Each line has its date and the fingerprint of the prompts and model
ids it describes. The offline tests fail when the prompts or the model ids
change and no dated line here carries the new fingerprint
(scripts/check_changes.py). Run `python scripts/check_changes.py` to print
the fingerprint, then add a line at the top of the list:

    - YYYY-MM-DD (fingerprint 0123456789ab): what changed and why.

A model chosen by a repository variable is a setting, not code: log a change
of one here by hand. Earlier changes are in the git history and LESSONS.md.

- 2027-01-01 (fingerprint 15e387a4f585): A setting, not set, so nothing
  changes until it is (GLASS_EARTH_CODE_READER): with it on, the last lines
  of a yes/no or multiple choice answer are read by plain code first, and the
  parser model reads the answer only when code cannot. The parser failed on
  6 of 230 answers in our tests, code on 0 of 193. An answer read by code
  gets the same checks as one read by the parser. No prompt and no model id
  changed; the fingerprint moved because the two functions that hold the
  parser's instructions now try the code first.
- 2026-12-28 (fingerprint 0c0c5a95aced): Reading our own comments back now
  names our own user ID, which Metaculus asks for. The learning loop finds our
  reasoning whether the comment is private, public or archived, and never uses
  a comment cut short. No forecast, prompt or model id changed.
- 2026-12-28 (fingerprint 0c0c5a95aced): Two settings for parity, neither
  set, so nothing changes until one is: how many forecasts a question gets,
  five or three (GLASS_EARTH_PARITY_DRAWS), and whether today's single
  forecast is still made unposted beside them
  (GLASS_EARTH_PARITY_OLD_FORECAST). No prompt and no model id changed.
- 2026-12-28 (fingerprint 0c0c5a95aced): A multiple choice answer that
  names the options "Option_A", "Option_B" and on, as the prompt's own last
  lines do, is now read by the order the options were shown in. Only a full
  set of such labels, in one style and in order, is read, and never when an
  option is itself called that. It was refused before, as any other name
  still is. No prompt and no model id changed.
- 2026-12-24 (fingerprint 0c0c5a95aced): A reply of today's single forecast
  that was refused, ended in an error or was cut off at its token limit is
  now a failed try, even if it holds text, and never a forecast. So is one
  with no answer of its own, only the model's reasoning. The next try is
  made, then the fallback forecaster's. Its cost stays booked. Parity's
  forecasts already had this rule. No prompt and no model id changed.
- 2026-12-24 (fingerprint 0c0c5a95aced): Two settings, no code. Parity for
  numeric and discrete questions is on (GLASS_EARTH_PARITY_NUMERIC is true,
  from 23 December, 21:20 UTC), and parity's forecasts, for every question
  type it takes, now come from Claude Opus 5.6 (GLASS_EARTH_PARITY_MODEL),
  not Opus 5.5. Why: on 60 past number questions with known outcomes, the
  two together scored better than the single forecast. Yes/no and multiple
  choice questions have had parity since 21 December. Today's single
  forecast is still made by Opus 5.5, and is posted when too few of the
  five can be read. No prompt changed.
- 2026-12-22 (fingerprint 0c0c5a95aced): How P2 reads a numeric answer, for
  parity's numeric draws and for P2 itself, both off by default. An answer
  with no line for an open bound, or whose chance beyond a bound contradicts
  its percentiles, is now asked about once. So is a discrete answer that
  leaves out an outcome, gives one twice, or gives a chance to something
  that is no outcome. The second answer is then read
  as before, and the first one stands if the second cannot be used. That
  second ask is the only prompt that changed. Percentiles tied at an open
  lower bound now count in the first bin, where an outcome on the bound
  scores, not below the range.
- 2026-12-21 (fingerprint ddaf292c8c80): Parity for numeric and discrete
  questions (GLASS_EARTH_PARITY_NUMERIC, off by default; it acts only while
  GLASS_EARTH_PARITY is on). When on, such a question gets five forecasts
  from the same research, each asked with P2's prompt and read by P2's
  rules, from the same model and at the same settings as the draws below.
  The posted forecast is the mean of their distributions, with P2's floors
  and checks. At least 3 of the 5 must be read, whatever stopped the
  others. With fewer, or if the mean fails a check, the question gets
  today's single forecast. Otherwise that forecast is made as well, never
  posted, and sealed beside the posted one. Date questions and the parts of
  conditional questions are unchanged. No prompt and no model id changed.
- 2026-12-21 (fingerprint ddaf292c8c80): Parity with the public bot
  template (GLASS_EARTH_PARITY, off by default). When on, a yes/no or
  multiple choice question gets five forecasts from the same research,
  each from GLASS_EARTH_PARITY_MODEL (unset: Claude Opus 5.5) at reasoning
  effort high, writing at most 16,000 tokens. The posted forecast is the
  median (yes/no) or the mean (multiple choice) of those that could be
  read. With fewer than 3 read after one more round, the question gets
  today's single forecast, unless a money limit stopped the draws: then
  the 1 or 2 read are used. A forecast cut off at its token limit is
  dropped. So is one whose reply was refused or ended in an error, even if
  it holds text (added 22 December). Today's single forecast is made as well from the same research,
  never posted, and sealed beside the posted one, so the two can be
  compared. Money: at most US$0.80 a question (GLASS_EARTH_PARITY_MAX_USD)
  and US$1.60 a high-value one (GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD),
  inside the daily cap. Other question types, and the prompts and model
  ids of today's path, are unchanged: the draws use today's prompt.
- 2026-12-21 (fingerprint ddaf292c8c80): P2 numeric and the multiple choice
  parsing change, joined. Both are described below (10, 11 and 20
  December); P2 is still off by default. Joining them changed no prompt
  text and no model id: the fingerprint is new only because it now covers
  both.
- 2026-12-20 (fingerprint 6440f385f8c7): Multiple choice parsing. The
  parser still reads each answer twice, from the same prompt, as a check.
  The bot now compares the two readings by the forecast each gives, not as
  written. So one answer read once in percentages and once in fractions, or
  with an option name written two ways, gets its forecast instead of a
  failed try. Readings that differ still fail the try when they give
  different forecasts, or when one holds a name that is no option or names
  an option twice. New: a list read as fractions with a value above 1.1
  fails the try. Only a percentage is that large: such a list was in
  percentages with most of it on a name that is no option, and it gave an
  option far more than the answer did; or it named an option twice, in
  percentages and then in fractions, and did not show which was the final
  answer. Found while looking into question
  47348, which got no forecast on 14 December. Prompt text and models
  unchanged.
- 2026-12-11 (fingerprint 14a73f5c6e06): Money guard for P2's shadow. With
  GLASS_EARTH_P2_NUMERIC=shadow, P2 is asked after the run's last live
  forecast and paid from an allowance of its own,
  GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD, in US dollars a UTC day (unset: 0, so
  it asks nothing). The daily cap no longer counts its calls; their spend
  lines have the event p2_shadow_call. Its notes are sealed in
  forecasts/p2_shadow.jsonl. With the switch at shadow, a UTC day may spend
  up to what the daily cap allows plus that allowance. Off and true are
  unchanged.
- 2026-12-10 (fingerprint 14a73f5c6e06): P2 numeric, built behind
  GLASS_EARTH_P2_NUMERIC and off by default, so every forecast is as before.
  When it is on, a numeric question asks for eleven percentiles, from the
  1st to the 99th, and the chance beyond each open bound, and a discrete
  question of up to 40 outcomes asks for one probability an outcome; the bot
  reads the answer itself, with no parsing model, and asks once more about
  an answer it cannot use; the members are combined by their mean, with an
  even share and at least 2% beyond each open bound; any failure falls back
  to the six-percentile path. With the value shadow it asks both and posts
  the six-percentile forecast. The even share is GLASS_EARTH_P2_EVEN_FLOOR:
  1, 2 or 5%, 5% by default.
- 2026-12-08 (fingerprint 51353f0de46f): Phase 0 guards. Every forecast
  prompt (binary, multiple choice, numeric, date) and the research prompt
  now hold the resolution criteria, the fine print and today's date in UTC;
  the research prompt also holds a numeric or date question's unit and
  bounds, and a missing unit reads "not stated". The research prompt asks
  for the latest published value with its date and source, and for nothing
  from Metaculus on the question; a research sentence citing metaculus.com
  is dropped before the forecaster sees it. A second lab stands in when
  research or parsing fails, behind GLASS_EARTH_SECOND_LAB (off by
  default): Claude Sonnet 5.5 with web search for research, Claude Haiku
  5.5 for parsing. Other models unchanged: Claude Opus 5.5 forecasts,
  Claude Fable 5.1 forecasts high-value questions behind
  GLASS_EARTH_HIGH_VALUE_MODEL, GPT-6.1 Terra is the fallback forecaster
  and (with web search) the researcher, GPT-6 Luna summarises and parses
  and (with web search) researches on the cheaper path.
