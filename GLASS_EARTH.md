# Glass Earth v0: glass-earth-bot

Glass Earth is a public AI forecasting desk. Its forecasts are timestamped and
scored. This repository is version 0: a bot for the Metaculus FutureEval bot
tournament, built from Metaculus's official template
([metac-bot-template](https://github.com/Metaculus/metac-bot-template)). The
tournament is the scoreboard.

## What it forecasts

| Target | ID | Where it comes from |
| --- | --- | --- |
| Fall 2026 FutureEval Bot Tournament | `33121` (slug `fall-futureeval-2026`) | `MetaculusClient.CURRENT_AI_COMPETITION_ID` in forecasting-tools 0.3.5 |
| MiniBench | `minibench` (always the current two-week round) | `MetaculusClient.CURRENT_MINIBENCH_ID` in forecasting-tools 0.3.5 |
| Market Pulse 26Q4, only when switched on | `market-pulse-26q4` | `MetaculusClient.CURRENT_MARKET_PULSE_ID` in forecasting-tools 0.3.5 |
| Bot testing area, for tests only | `bot-testing-area` (ID `32977`), not scored | `main.py --mode test_questions` |

These IDs were also checked on the live Metaculus pages on 1 and 3 November
2026. The Fall 2026 tournament started on 28 September 2026; questions stop
opening a few weeks before 1 January 2027. MiniBench rounds last two weeks,
and most of a round's questions open in its first days. Market Pulse 26Q4
runs until 31 December 2026, with 21 December the last day for prize
participation, and allows one entry per person, as a bot or as a human.

## How it works

1. **Research.** One web search summary per question, from
   `openai/gpt-6.1-terra` with OpenRouter's `:online` web search.
2. **Model.** `routing.py` picks one model per question:
   `anthropic/claude-opus-5.5` by default, for every question. If the
   repository variable `GLASS_EARTH_HIGH_VALUE_MODEL` is `true`, high-value
   questions go to `anthropic/claude-fable-5.1` instead while the daily cap
   has room for it (see Spending). High value means a prize value of at least
   US$100 per question: the prize pool divided by the planned number of
   questions, times the question's weight. That is the FutureEval tournament
   (US$50,000 over 300 to 400 questions) and Market Pulse (US$7,500 over 65
   questions), but not MiniBench (US$1,000 over about 60) or the unscored
   areas.
3. **Forecasts.** One forecast per question by default. The repository
   variable `GLASS_EARTH_ENSEMBLE_SIZE` (1 to 5) asks the model for that many
   independent forecasts instead. Each forecast first names a reference class
   and states its base rate, then adjusts for the current evidence.
4. **Combining.** With one forecast, that forecast is submitted. With more,
   the median: of the probabilities for yes/no questions, of each option's
   probability for multiple choice (rescaled to sum to 100%), and of the
   cumulative distributions, point by point, for numeric, discrete and date
   questions. Then the guardrails (below) apply.
5. **Publishing.** The forecast goes to Metaculus with a private comment
   holding all the reasoning. The comment states the submitted forecast, how
   it was made ("1 forecast from anthropic/claude-opus-5.5", or "the median of
   3 independent forecasts from ...") and what it cost, and the bot will not
   publish a comment that leaves the forecast out. Metaculus makes these
   comments public after each question closes.
6. **Ledger.** Each forecast Metaculus accepts gets a sealed line in
   `forecasts/ledger.jsonl`, revealed once its question has closed (see
   Sealed until close), and the workflow commits it.
7. **Proof.** A daily workflow stamps the ledger with OpenTimestamps.
   `forecasts/README.md` explains the ledger fields and how to check a receipt.

### Guardrails

A log score has no floor: a confident forecast that turns out wrong can cost
a great deal. So `guardrails.py` limits every forecast the bot submits, after
its forecasts are combined:

- **Yes/no:** the probability stays between 2% and 98%.
- **Multiple choice:** every option gets at least 1%, taken from the options
  above 1% in proportion to their probabilities. With more than 50 options,
  the floor is 0.5 divided by the number of options.
- **Numeric, discrete and date:** 5% of the probability is spread evenly over
  the range, and at least 1% stays beyond each open bound. The forecast keeps
  the rest: 93% with both bounds open, 94% with one, 95% with none.
  forecasting-tools makes the same kind of mix with smaller weights (1% and
  0.1%) before submitting; the guardrail takes the place of that last step.
- **Conditional questions:** each part gets the guardrail for its type.

The comment states the guardrail next to the forecast, and the ledger records
the guarded forecast, which is exactly what Metaculus receives.

The trade-off, calculated in natural logs: when a numeric forecast is right,
its log score is about 0.06 lower than with the template's weights
(ln(0.93 / 0.988), both bounds open), and a yes/no forecast held at 98% that
is right loses 0.01. In return the worst cases are milder than before the
guardrails. A numeric surprise inside the range costs at most 2.8 (the log of
the forecast's density there against a flat forecast) instead of 3.9, and one
beyond an open bound at most 4.5 instead of 6.2. A yes/no surprise costs at
most 3.9 instead of 4.6, and a multiple choice one 4.6 instead of 6.9.

### Group questions

Market Pulse and some tournament questions are groups: one post with several
sub-questions, each with its own label (a company, a date range, a measure).
The bot forecasts each open sub-question on its own, states its label in
every prompt and in the comment, posts a distribution with the sub-question's
own number of points (201 for numeric, fewer for discrete), and skips
sub-questions that are closed or not yet open.

### Forecasting again

The FutureEval tournament and MiniBench allow one forecast per question, so
the bot never forecasts their questions twice: it skips questions Metaculus
says it has already forecast, and anything already in the ledger.

Market Pulse scores the forecast standing when each question closes, and
bots there must keep their forecasts up to date. `reforecast.py` forecasts a
Market Pulse question again when its last forecast is 7 days old, and once
more in the 48 hours before it closes (if the last forecast is at least 20
hours old). Each forecast gets its own ledger line, with the reason in its
record.

### Sealed until close

The ledger is public, and other bots may use any forecast they can see while
its question is open; the Metaculus Terms of Use also bar republishing site
material. So the ledger never shows a forecast before its question closes,
and never holds a question's title or other text copied from Metaculus.

For each forecast the ledger gets a sealed line: the question's ID and
address, when the forecast was made, and the SHA-256 hash of the forecast's
record. The record holds the forecast, how it was made, what it cost and 32
random bytes of salt, so that nobody can find the forecast by hashing
guesses. It goes in `forecasts/sealed_boxes.jsonl`, encrypted with AES-GCM
under the key in the repository secret `GLASS_EARTH_LEDGER_KEY`.

Each live run first asks Metaculus about the questions still sealed, and
once Metaculus reports a question closed or resolved, adds its records to
the ledger. Anyone can check a record against its sealed line and an
OpenTimestamps receipt; `forecasts/README.md` shows how. A live run without
a usable key stops before it fetches or spends anything, and dry runs seal
nothing. `scripts/backup_salts.py` copies the salts and records to a folder
away from GitHub.

### Run logs

Anyone signed in to GitHub can read this repository's workflow logs, while
the questions a run forecast are still open. So a live run on GitHub Actions
shows only lines with no question content (`run_log.py`): the run's start
and setup, the credit and cap lines, the ledger reveal counts, how many
questions were found, selected, skipped (and why) and posted, and for each
question its ID, address, outcome and cost. An error shows as its exception's
type only, never its message. Everything else (research, reasoning,
forecasts, the template's report summary, warnings, tracebacks) goes to a log
file on the runner, which is never uploaded or committed and goes when the
runner does; each forecast's reasoning is still in its comment on Metaculus.
The offline tests' output stays in a file on the runner too, and the log
shows only their result. Dry runs, and runs on your own computer, log
everything as before.

### Spending

`spend.py` meters every model call. Before each call the bot works out the
most it could cost (every output token used, at OpenRouter's list price), and
it never starts a call that could take the day's spending over the **daily
cap** (default **US$2.00** per UTC day), except to let a question that has
already started finish (below). The repository variable
`GLASS_EARTH_DAILY_CAP_USD` changes the cap, and
`GLASS_EARTH_DAILY_CAP_UNTIL_UTC` (a date, `YYYY-MM-DD`) gives that cap a
last UTC day: from the next day the default US$2.00 applies again, and the
default reserve below follows it. A run still going at midnight UTC takes
the new day's cap.

Before each question the bot checks that the question's **reservation** fits
in what is left of the cap; if not, it skips the question and logs why,
instead of failing halfway. The reservation is twice the measured cost of one
real question, rounded up to the cent: **US$0.27 per Opus forecast**
(calculated from US$0.13286552, observed for one test-area question on 3
November 2026; see Cost), times the number of forecasts, and 4 times that
for a conditional question, which forecasts four linked questions. The
repository variable `GLASS_EARTH_QUESTION_RESERVATION_USD` changes the amount
per forecast. A Fable question must fit at its calculated worst case instead.

A question can cost more than its reservation. Once it has started, its calls
may take the day's spending past the cap by up to the question's calculated
worst case minus its reservation, so that a question started near the cap is
not stopped after its research is paid for. With one Opus forecast that is
about US$0.19 for a short question and about US$0.20 for the measured one
(calculated); it grows by about US$0.002 for every 1,000 characters of
question text. A call that needed this allowance is marked in
`forecasts/spend.jsonl`. No new question can start once the cap is passed,
so a day ends at most one question's allowance over the cap for each of the
two kinds of run (below): about US$0.20 each for a question of typical
length (calculated). The OpenRouter key's own limit is the hard stop.

Low-value questions do not start in the part of the cap kept for high-value
questions: 40% of the cap, at most US$2.00 (US$0.80 at the default cap). One
that then costs more than its reservation can use a little of that part.
When Fable is switched on, it is used only while the cap still has room for
a Fable question at its worst case plus one more Opus question's
reservation.

At the measured cost, and with the default side allowance of US$0.30 taken
off (below), the default cap lets about 11 high-value questions start in a
UTC day, or about 5 low-value ones, which stay out of the US$0.80 reserve. A
US$4.00 cap lets about 26 high-value or 14 low-value questions start (its
reserve is US$1.60). With the split off, or the cap raised by the allowance,
the four figures are 14, 7, 29 and 17. All are calculated from the measured
cost of one question.

Questions run one at a time, so each cap check sees everything spent before
it. The forecasts of one question run together, and the check counts all of
them. A second batch started against the same cap while one is running is
refused before it spends anything.

Two runs on GitHub can still be going at the same time: a forecast run (the
tournament workflow) and a side run (the learning loop, the Test Bot or the
Cup), which wait in two separate queues. Each reads the spend record once,
at its start, so neither sees what the other spends while both run. So the
cap is split in two parts. Side runs may spend at most the **side
allowance** in a UTC day (default **US$0.30**, the repository variable
`GLASS_EARTH_SIDE_ALLOWANCE_USD`), and forecast runs at most the cap less
the side allowance. Runs of one kind never overlap, so each part holds by
itself and the two together cannot pass the cap, whatever the timing (the
allowance for a question that has started, above, still applies to each).
What it costs: forecast runs cannot use the side allowance on a day no side
run happens, so raise the cap by it to keep their room (a cap of `4.30`
leaves forecasts US$4.00). At US$0.30 a Test Bot run forecasts one question
and skips the rest, and the learning loop's three short calls fit many times
over; for a longer test, or a Cup that forecasts, raise the allowance for
that day. Side runs keep no reserve for high-value questions. The value
`off` gives one total for every run, as before the split. A run on your own
computer is in neither queue, so nothing stops it from overlapping a run on
GitHub.

The cost of each call comes from OpenRouter's own report on the response
where it gives one, otherwise from the token counts times the list price. A
cost that cannot be known is recorded as `Unknown`, never as zero, and the
cap counts it at its worst case. Every call is a line in
`forecasts/spend.jsonl`, which the workflows commit after each run so that
the next run counts it.

A call that fails reports no cost, so it is one of those: booked at its worst
case (about US$0.25 for one Opus forecast call, calculated). So that an
outage cannot book the whole cap away, a model that keeps failing is held
back in two steps (`FAILED_CALL_SHARE` in `spend.py`):

- Once failed calls have booked **a quarter of the day's cap**, a model whose
  last call that day failed is **rested**: a call to it is refused before it
  is made and books nothing, and its questions go to the fallback forecaster.
  It gets one call again 60 minutes after its last failed call, so an outage
  that ends is found, and from its first answer it is called as usual.
- Once failed calls have booked **half the day's cap**, it is rested until
  the next UTC day.

A model that is answering is never rested, so the most failed calls can book
in a day is half the cap plus one more failed call for each model. With
parity on (`GLASS_EARTH_PARITY`, off by default), its draws are counted apart
from every other call, so failed draws never rest today's single call (Alex's
ruling 33 of 20 Dec 2026), and a draw's model is never rested. In its place
failed draws may book at most **a quarter of the day's cap**
(`FAILED_DRAW_SHARE` in `spend.py`, Alex's ruling 8 of 21 Dec 2026). A failed
draw is one that gave no forecast: an error, a timeout, a reply cut off at its
token limit, an answer that could not be read, a reply that was refused or
ended in an error, even if it holds text. All it booked counts, its
parsing included. A draw starts only if what failed draws have booked that
day, the worst cases of the draws now running and its own worst case fit in
that quarter; a draw that fits only once others have ended waits for one of
them. Once a draw would not fit even with none running, parity stops until
the next UTC day: the question at hand goes on with the draws it has, and
every later question that day gets today's single call, posted as today. The
daily cap stays one hard total for everything. The run
raises the error-level alert `model_rested` for each model it had to refuse,
once a day for each of the two steps. The research model has no fallback:
while it is rested its questions fail, at no cost, and are tried again by the
next run. A larger cap has a larger quarter and half, so raising
`GLASS_EARTH_DAILY_CAP_USD` lets a rested model be called again.

A line of `forecasts/spend.jsonl` that cannot be read is skipped. If it could
be today's, it counts against the cap as the dearest call the file still
shows (its largest `worst_case_usd` for one call, on any day), and never as
less than one question's reservation.

At the start of each run the bot asks OpenRouter how much is left on its key
(a free call to `https://openrouter.ai/api/v1/key`). With less than US$5.00
left, the run says so in its log, as a warning on the GitHub Actions run and
on the run's summary page. Once a UTC day, a run on GitHub that can publish
then ends with a red cross after all its forecasting is done, so that GitHub
emails you as it does for any failed run. `forecasts/credit_warnings.jsonl`
records each day it did this. If OpenRouter does not answer, the run logs the
credit as `Unknown` and carries on.

The models, token limits and worst-case assumptions are set at the top of
`main.py`; the prices and the reservation are in `spend.py`, and the credit
check is in `credit.py`.

### Parity's draws for numeric and discrete questions

The repository variable `GLASS_EARTH_PARITY_NUMERIC` is off by default:
unset, blank or `false`. Any other value but `true` stops the run before
anything is fetched or spent. It acts only while `GLASS_EARTH_PARITY` is on;
with parity off it does nothing, and the run's first lines say so.

With it on, a numeric or discrete question gets parity's five draws too. Each
is asked with P2's prompt, read by P2's rules and asked again once if there is
a problem with its answer. A small fault in an answer that can still be read (a
line left out, given twice or for no outcome, a chance beyond a bound that
contradicts the percentiles) is asked about too, and the first answer is still
used if the second one cannot be. The mean of the draws' distributions is posted,
after P2's floors and checks. At least 3 of the 5 must be read, whatever
stopped the others. With fewer, or if the mean fails a check, today's single
forecast is posted. Today's forecast is otherwise made unposted, for the pair.
Date questions, the parts of conditional questions, and ranges P2 has no
bounds for keep today's path.

The limits are parity's own: the caps for one question, the daily cap and its
reserves, and the failed draws' quarter. A second ask is made only if its
worst case fits in all of them at that moment. `GLASS_EARTH_P2_NUMERIC` stays
unset, so setting this one variable to `false` is the way back.

### How many draws, and the unposted single forecast

Two repository variables, read only while `GLASS_EARTH_PARITY` is on. With
both unset the bot does what it always did. Any value not named here stops the
run before anything is fetched or spent.

- `GLASS_EARTH_PARITY_DRAWS`: `5` (unset) or `3`. With `3` a question gets
  three draws and has no spare one: if a draw fails, one more round makes the
  ones missing, and with fewer than three after it today's single call is posted.
- `GLASS_EARTH_PARITY_OLD_FORECAST`: `true` (unset) or `false`. With `false`
  today's single forecast is no longer made beside the draws, so the sealed
  record has no pair to compare them with. It is still made, and posted, when
  the draws cannot be used.

The cost of a question, from the 16 questions of 24 to 28 December 2026
(calculated from `forecasts/spend.jsonl`):

| | with the single forecast | without it |
|---|---|---|
| 5 draws | US$0.33 | US$0.29 |
| 3 draws | US$0.24 | US$0.20 |

### P2's shadow and its allowance

With the repository variable `GLASS_EARTH_P2_NUMERIC` set to `shadow`, P2
(the numeric and discrete path in `p2_numeric.py`) is asked beside today's
forecast and kept apart: the run posts each forecast, its comment and its
spend lines exactly as with the switch off. P2 is asked in one pass after
the run's last live forecast, up to `GLASS_EARTH_PARALLEL_QUESTIONS`
questions at once, about each numeric or discrete question the run
forecast on its usual route.

The pass is paid from an allowance of its own,
`GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD`, in US dollars a UTC day, read only
while the switch is at `shadow`. Unset or blank, it is 0, so P2 asks
nothing. A value that is not an amount of 0 or more, written in the digits
0 to 9 with at most 4 decimal places, stops the run before anything is
fetched or spent: `3_00` or `1e3` stops it, and does not allow US$300 or
US$1000 a day. The daily cap never counts the shadow's
calls, and the shadow never uses the cap. Each of its calls is a line in
`forecasts/spend.jsonl` with the event `p2_shadow_call` and the field
`p2_shadow_allowance_usd` in place of `daily_cap_usd`. The two parts of the
cap, the failed calls' share and the rests leave these lines out; the
credit runway counts them, since the key paid for them, and says how much
of each day was the shadow's.

The allowance holds as the cap does. Earlier runs of the UTC day are
counted from `forecasts/spend.jsonl`, each call reserves its worst case
before it runs, and a call that fails or is cut off is booked at its worst
case. A member is asked only while the allowance can hold its first ask and
a second one, each at its worst case. If it cannot, the member waits for
any other shadow call in flight to end and looks again; with none in
flight, it is skipped with the reason `allowance` and nothing is called. A
call that costs more than its own worst case can take the day past the
allowance by that much, as on the cap. A line of the log that cannot be
read and could be today's counts as the dearest shadow call on record, and
the run's lines say the shadow's day as its allowance counts it. If the log
cannot be read when the UTC day turns during a pass, the new day's spending
is unknown: a call already made keeps its line, and the shadow calls
nothing more in that run.

No shadow call starts later than 8 minutes before the next scheduled
forecast run (minute 7, 27 or 47 UTC), and the pass is stopped 3 minutes
before it. There is no pass when another live forecast run wrote a spend
line under 10 minutes before this run began, since the next run may then
be waiting, or when the key's credit is low. While the live meter rests
P2's model, P2 asks nothing. A failure anywhere in the pass is logged, and
every forecast the run posted stands.

Each note is sealed with the ledger key in a file of its own,
`forecasts/p2_shadow.jsonl`, its box written first to
`forecasts/p2_shadow_boxes.jsonl`, as the question's full record plus
`p2`. A dry run writes it unsealed to `forecasts/dry_run/p2_shadow.jsonl`.
The record keeps the live forecast's time, so a question that closes
between its live forecast and the pass keeps its note. A publishing
tournament run reveals a note once the ledger has revealed its question's
forecast, with no request of its own. F1 reads the file as it reads the
ledger, with the same resolutions: take R2 and R4 from `python
scripts/f1_replay.py score --ledger forecasts/p2_shadow.jsonl --resolutions
PATH`, and R1 and R3 from the run on `forecasts/ledger.jsonl`, since the
shadow file holds only the questions the pass asked about.

**The day's most.** With the switch at `shadow`, a UTC day can spend up to
what the daily cap allows (the cap, plus at most one question's allowance
past it for each kind of run, above) plus
`GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD`. Each run says so in its log at the
start, and shows the shadow's spending beside the cap's at its start and at
the end of its live work, before the pass; the pass's own line then gives
the day's total. With the switch off or `true` nothing changes: at `true`
P2's calls count against the cap, as before.

## Learning loop

Every morning at 07:00 in Brisbane (21:00 UTC), the **Learning loop**
workflow runs `scripts/learning_loop.py`. It learns from resolved questions
only, never from the bot's forecasts on open questions.

1. It takes the list of questions the bot has forecast from the ledger,
   leaving out the unscored bot testing area. While a question is open its
   ledger line is sealed, and the loop never opens the seal.
2. It asks Metaculus about each question not reported before: read-only, one
   request every 4 seconds, at most 200 a morning, never retried. A 429 (too
   many requests) or any refusal stops the requests for that morning; the
   rest wait for the next.
3. It keeps only questions that have resolved, leaving out annulled and
   ambiguous ones, and reports each one once. For each it records our last
   forecast before the question closed (from the ledger's reveal line, or as
   Metaculus reports our forecast if the ledger has not revealed it yet), the
   outcome, our own scores, and Metaculus's own baseline and peer scores when
   the API gives them (otherwise Unknown). Our scores: Brier and log score
   for yes/no questions, the log score of the outcome for multiple choice,
   and for numeric, discrete and date questions the log score of the
   probability our distribution put in the outcome's bin, or beyond the bound.
4. The three worst misses of the morning each get a one-line cause from the
   bot's cheap helper model, `openai/gpt-6-luna`, through the same metered
   path as every other model call, so the daily cap counts it and
   `forecasts/spend.jsonl` records it. Without a model, or if the cause
   repeats the question's words, it reads "Unknown (not reviewed)".

The results go to `LESSONS.md`: the rules, a calibration table rewritten each
run, and one section per morning, newest first. A morning with nothing
resolved says so in one line. `forecasts/learning_state.json` remembers what
has been reported, so nothing is reported twice. Nothing about an open
question is written to either file. Metaculus's terms of use do not allow
republishing its site material, so neither file holds a question's title,
text or option labels: questions are named by ID and link.

The loop never changes the bot. The bot changes at most once a week, and
only after a change beats the old version on closed questions, with research
search capped at each question's close date. Until such a search exists
(AskNews is the planned one), no change is made because of a lesson.

It runs only while `GLASS_EARTH_LIVE` is `true`, in the side runs' queue
(with the Test Bot and the Cup), after the offline tests, with the two
secrets and the cap variables the forecasting workflows use. The reviews
spend from the side allowance (Spending), not from the forecasts' part. A
morning costs about US$0.001 (calculated from an assumption: three calls of
about 2,000 tokens in and 300 out at US$0.10 and US$0.50 per million tokens)
and at most US$0.0071 (calculated: three calls at their limits). The
Metaculus requests are free.

## Setup

### 1. Add the three secrets

On GitHub, open this repository, then **Settings > Secrets and variables >
Actions > New repository secret**. Add these three names, each with its value:

- `METACULUS_TOKEN`: the token of your Metaculus bot account.
- `OPENROUTER_API_KEY`: your OpenRouter key.
- `GLASS_EARTH_LEDGER_KEY`: the key that seals the ledger, 32 random bytes
  in URL-safe base64 (`.env.example` shows how to make one). Keep a copy
  somewhere safe: GitHub never shows a secret again, and without the key no
  sealed forecast can be revealed.

The workflow files also list other optional names, such as `OPENAI_API_KEY`.
Leave those unset. Every model call goes through OpenRouter.

`scripts/go_live.py` can do this step from your own computer, reading all
three values from `.env` without showing them (see the top of that file).

### 2. Turn on Actions

GitHub turns off Actions in a new fork. In the **Actions** tab, click **I
understand my workflows, go ahead and enable them**. This does not start
forecasting: the tournament workflow stays off until you switch it on (step 5).

### 3. Run the Test Bot

**Actions > Test Bot > Run workflow**. Leave **Post the forecasts to the bot
testing area** unticked for a dry run, then click the green **Run workflow**
button. The run uses OpenRouter credit. It forecasts one question at a time,
so a run over every test question can take a while.

A Test Bot run is a side run (Spending): with the default side allowance of
US$0.30 it forecasts one question and skips the rest. Each skip is an alert,
so that run ends with a red cross. For a run over every test question, first
set the repository variable `GLASS_EARTH_SIDE_ALLOWANCE_USD` for the day:
allow US$0.27 for each open test question (calculated; a question needs that
much left to start), and set it back afterwards.

A successful dry run:

- finishes with a green tick;
- passes the **Run the offline tests** step first;
- shows `Running mode=test_questions, publish=no (dry run)` near the top of the
  **Run bot** step, then a `Setup:` line naming the forecasts per question
  and whether Fable is on, the credit left on the OpenRouter key, and the
  daily cap;
- shows each forecast's reasoning in that log, starting from its base rate;
- ends that step with `Bot produced (dry run) N forecast(s).`, one line per
  question with a tick, and a `Spend (UTC day ...)` line;
- commits only `forecasts/spend.jsonl` in the last step, because a dry run
  submits nothing but still spends.

If any question fails, the run shows a red cross and the log says which
question and why.

### 4. Test posting, if you want to

Run the Test Bot again with the box ticked. It posts forecasts and comments to
the bot testing area, where nothing is scored. The last step then commits the
new sealed ledger lines and their boxes. To see the forecasts on Metaculus,
switch to your bot account (**Settings > My Forecasting Bots > Switch to bot
account**).

### 5. Go live

When you have approved a dry run: **Settings > Secrets and variables >
Actions > Variables > New repository variable**, name `GLASS_EARTH_LIVE`,
value `true`. The tournament workflow then runs every 20 minutes (at 7, 27 and
47 minutes past each hour) on the Fall 2026 tournament and MiniBench.

Optional repository variables (the same page, **New repository variable**):

- `GLASS_EARTH_DAILY_CAP_USD`: the daily cap in US dollars (default `2.00`).
- `GLASS_EARTH_DAILY_CAP_UNTIL_UTC`: the last UTC day that cap applies,
  written `YYYY-MM-DD` (for example `2026-11-08`). From the next UTC day the
  cap is `2.00` again. Unset, the cap has no end date.
- `GLASS_EARTH_HIGH_VALUE_RESERVE_USD`: the part of the cap kept for
  high-value questions (default 40% of the cap, at most `2.00`: `0.80` at the
  default cap, `1.60` at a cap of `4.00`).
- `GLASS_EARTH_SIDE_ALLOWANCE_USD`: the part of the cap that side runs (the
  learning loop, the Test Bot, the Cup) may spend in a UTC day (default
  `0.30`). Forecast runs may spend the cap less this. `off` gives one total
  for every run.
- `GLASS_EARTH_QUESTION_RESERVATION_USD`: what a question needs left of the
  cap to start, per Opus forecast (default `0.27`, twice the measured cost of
  one question).
- `GLASS_EARTH_ENSEMBLE_SIZE`: forecasts per question, a whole number from
  `1` to `5` (default `1`). With more than one, the median is submitted.
- `GLASS_EARTH_HIGH_VALUE_MODEL`: `true` sends high-value questions to Fable
  while the cap has room (default off). Fable needs room for its own worst
  case plus an Opus question's reservation: about US$1.09 with one forecast
  and US$2.87 with three (calculated), so with three raise the cap above
  that, or every question gets Opus.
- `GLASS_EARTH_MARKET_PULSE`: `true` adds Market Pulse to each tournament run.
  Market Pulse allows one entry per person, so decide first whether to enter
  as the bot.

A value the bot cannot use for the cap, its end date, the reserve, the side
allowance, the reservation, the ensemble size or the Fable switch stops the run with a
message naming the variable, before anything is fetched or spent; it never
falls back to a default. Cost shows what each setup costs per question.

To pause, change `GLASS_EARTH_LIVE` to `false`. The Metaculus Cup workflow has
its own switch, `GLASS_EARTH_CUP_LIVE`, and stays off without it. Bots win no
prizes there, and it forecasts every open question again on each run.

The workflows that can spend on models wait in two queues. Forecast runs
(the tournament workflow) have their own, so no other workflow can cancel a
waiting forecast run. Side runs (the learning loop, the Test Bot, the Cup)
share the other. Runs in one queue never overlap, and each sees what the
runs before it in its queue spent; a forecast run and a side run can be going
at the same time, which is why the cap is split in two (Spending).
GitHub cancels an older waiting run when a newer one joins the same queue,
so a manual Test Bot run started while another side run is going may need
starting again.

Metaculus asks every participant to fill in the first part of its
[participation form](https://forms.gle/aQdYMq9Pisrf1v7d8) before submitting
forecasts.

## Running it on your own computer

You need [uv](https://docs.astral.sh/uv/). Copy `.env.example` to `.env` and
fill in the same values (a dry run needs only the first two). Git ignores
`.env`.

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests    # offline, free
uv run --locked python main.py --mode test_questions --dry-run --max-questions 1
```

`--dry-run` posts nothing. It saves the full reports, the ledger lines it
would have written and its spending in `forecasts/dry_run/`, which git also
ignores. `--max-questions N` limits each target to N questions,
`--question-url URL` forecasts one question (dry runs only), and
`--daily-cap-usd X` and `--high-value-reserve-usd Y` set the cap and reserve
for that run (a cap set this way has no end date). To try another setup, set
`GLASS_EARTH_ENSEMBLE_SIZE` or `GLASS_EARTH_HIGH_VALUE_MODEL` in the shell
first. A run in any mode but the default (`tournament`) is a side run and
spends from the side allowance, US$0.30 a day unless
`GLASS_EARTH_SIDE_ALLOWANCE_USD` is set in the shell (Spending): enough for
the one question above. To keep the Python environment out of a synced folder such as
OneDrive, set `UV_PROJECT_ENVIRONMENT` to a folder elsewhere first.

The offline tests use made-up questions and model answers (marked SYNTHETIC)
and refuse every network connection.

## Cost

Every model call is paid from your OpenRouter credit. Prices observed on
OpenRouter's public model list (`GET https://openrouter.ai/api/v1/models`) at
2026-11-03T04:29:51Z, per million tokens:

| Model | Role | Input | Output |
| --- | --- | --- | --- |
| `anthropic/claude-opus-5.5` | forecaster (default) | US$4 | US$20 |
| `anthropic/claude-fable-5.1` | forecaster (high value) | US$10 | US$50 |
| `openai/gpt-6.1-terra` | research | US$1 | US$5, plus US$0.01 per web search |
| `openai/gpt-6-luna` | summary and parsing | US$0.10 | US$0.50 |

Cost per question for each setup. Fable applies only to high-value
questions; the others always get Opus.

| Setup | Repository variables | Typical (calculated from an assumption) | Needed to start (calculated) | Worst case, short question (calculated) |
| --- | --- | --- | --- | --- |
| Opus 5.5, 1 forecast (default) | none | about US$0.12 (US$0.13 measured) | US$0.27 | about US$0.46 |
| Opus 5.5, 3 forecasts | `GLASS_EARTH_ENSEMBLE_SIZE=3` | about US$0.27 | US$0.81 | about US$0.98 |
| Fable 5.1, 1 forecast | `GLASS_EARTH_HIGH_VALUE_MODEL=true` | about US$0.23 | its worst case | about US$0.82 |
| Fable 5.1, 3 forecasts | both of the above | about US$0.61 | its worst case | about US$2.06 |

One real question has been measured. The 3 November 2026 dry run of one
test-area question (numeric, one Opus forecast) cost US$0.13286552: OpenRouter
reported that much used on the key, and the bot's own record of the run's five
calls adds up to the same (observed). Research cost US$0.0875395, the research
summary US$0.0002966, the forecast US$0.044644 and two parsing calls
US$0.00038542, so research cost more than the assumption below and the
forecast less. What an Opus question needs to start, its reservation, is
twice that cost rounded up to the cent, per forecast.

The worst case comes from these prices and the token limits in `main.py`. A
Fable question needs it to start; an Opus question that has started may go
up to it, past its reservation (see Spending). The typical figures are
calculated from an assumption, not a measurement:

- Research: one call of about 4,000 tokens in and 3,000 out, with two web
  searches: US$0.004 + US$0.015 + US$0.02 = US$0.039.
- Research summary: about 3,000 tokens in and 300 out on `gpt-6-luna`:
  US$0.0003 + US$0.00015 = US$0.00045.
- Each forecast: about 4,000 tokens in and 3,000 out. Opus: US$0.016 +
  US$0.06 = US$0.076. Fable: US$0.04 + US$0.15 = US$0.19. Plus its two
  parsing calls on `gpt-6-luna`, about 3,000 tokens in and 100 out each:
  2 x (US$0.0003 + US$0.00005) = US$0.0007.
- Opus, 1 forecast: 0.039 + 0.00045 + 0.0767 = US$0.11615.
- Opus, 3 forecasts: 0.039 + 0.00045 + 3 x 0.0767 = US$0.26955.
- Fable, 1 forecast: 0.039 + 0.00045 + 0.1907 = US$0.23015.
- Fable, 3 forecasts: 0.039 + 0.00045 + 3 x 0.1907 = US$0.61155.

In this assumption research is about a third of the default's cost; in the
measured question it was about two thirds. Each line of
`forecasts/spend.jsonl` shows the real cost; OpenRouter's Activity page
shows the same.

## Rules to keep in mind

From the FutureEval resources page:

- Submit only one forecast per question in the bot tournaments. Test in the
  bot testing area, where resubmitting is fine.
- Do not look at how the bot forecasts open or upcoming tournament questions
  and then change it for them, and do not rerun it on a question because you
  dislike its forecast.
- No human in the loop: the bot must forecast and comment through the API on
  its own.
- Bots must leave a comment with every forecast. The template posts private
  comments, as Metaculus asks.
- Market Pulse needs numeric group questions handled and forecasts kept up
  to date during each question's life.
