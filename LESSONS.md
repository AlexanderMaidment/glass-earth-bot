# Lessons

What glass-earth-bot learns from the questions it has forecast, once they resolve. Every morning at 07:00 in Brisbane (21:00 UTC), `scripts/learning_loop.py` asks Metaculus about the questions in the bot's ledger and reports here the ones that have newly resolved. Each run rewrites this file from `forecasts/learning_state.json`.

## Rules

- Resolved questions only. The loop never learns from the bot's forecasts on open questions, and nothing about an open question is written here or in the state file.
- Annulled and ambiguous questions are left out, and so are the questions of the unscored bot testing area.
- The bot changes at most once a week, and only after the change beats the old version on closed questions, with research search capped at each question's close date.
- Until a date-capped search exists (AskNews is the planned one), no lesson-driven change is made. These lessons are notes; they change nothing by themselves.
- Questions are named by their Metaculus ID and link only. Metaculus's terms of use do not allow republishing its site material, so no question title, question text or option label is copied here or into the state file, and each cause describes the miss in its own words.

## How the numbers are worked out

- Observed: each outcome, and Metaculus's own baseline and peer scores for our forecast, from the Metaculus API. Unknown when the API does not give them. A multiple choice outcome is shown by its place in the question's list of options.
- Calculated: every other number, here, from the bot's last forecast before the question closed: as the ledger's reveal line gives it after the close, or as Metaculus reports our forecast when the ledger has not revealed it yet.
- Brier score (yes/no questions): the forecast probability of Yes minus the outcome (1 for Yes, 0 for No), squared. 0 is perfect and 1 the worst.
- Log score: the natural log of the probability the forecast gave to what happened. 0 is perfect; lower is worse. For numeric, discrete and date questions, that probability is the mass the forecast's distribution put in the outcome's bin, or beyond the bound when the outcome fell outside the range.
- Above uniform: the log score minus that of a uniform forecast, which gives 50% to each side of a yes/no question, an equal share to each option, and for numeric, discrete and date questions 5% beyond each open bound (an assumption) with the rest spread evenly over the bins. Below 0 means the forecast did worse than spreading its probability evenly.
- Worst misses: each morning, the three forecasts furthest below 0 above uniform, so that question types compare fairly. Each gets a one-line cause from the bot's cheap helper model, which sees only the resolved question, its outcome, our forecast and the bot's own reasoning when Metaculus has it. A cause that repeats the question's own words is withheld. "Unknown (not reviewed)" means no model reviewed it, or its cause was withheld.
- Assumption: a probability below 0.000001 counts as 0.000001, so that one outcome a forecast all but ruled out cannot make a mean infinite.
- Unknown means a number could not be worked out. It is left out of the means and never counted as zero.

## Calibration so far

From the 277 resolved questions reported so far.

Yes/no questions, by our forecast of Yes. Each bin holds forecasts from its lower edge up to, not including, its upper edge; the last one includes 100%.

| Forecast of Yes | Count | Mean forecast | Observed frequency of Yes |
| --- | --- | --- | --- |
| 0% to 10% | 4 | 3.5% | 0% |
| 10% to 20% | 15 | 15.8% | 26.7% |
| 20% to 30% | 15 | 23.2% | 33.3% |
| 30% to 40% | 17 | 34.3% | 52.9% |
| 40% to 50% | 15 | 42.6% | 33.3% |
| 50% to 60% | 13 | 54.5% | 61.5% |
| 60% to 70% | 7 | 62.3% | 71.4% |
| 70% to 80% | 7 | 73.9% | 100% |
| 80% to 90% | 2 | 87% | 100% |
| 90% to 100% | 1 | 90% | 100% |

By question type:

| Type | Count | Mean Brier | Mean log score | Mean above uniform |
| --- | --- | --- | --- | --- |
| Yes/no | 96 | 0.209 | -0.604 | 0.089 |
| Multiple choice | 37 | n/a | -1.149 | 0.443 |
| Numeric | 79 | n/a | -4.790 | 0.457 |
| Discrete | 65 | n/a | -3.385 | 0.585 |
| Date | 0 | n/a | n/a | n/a |

## Mornings

Newest first.

### 2 January 2027

15 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46708](https://www.metaculus.com/questions/46451/) | Yes/no | No | 23% Yes | 0.053 | -0.261 | 0.432 | 38.8 | 4.3 |
| [Question 46733](https://www.metaculus.com/questions/46477/) | Multiple choice | option 4 of 4 | 57% on the outcome | n/a | -0.562 | 0.824 | 55.7 | 11.3 |
| [Question 46753](https://www.metaculus.com/questions/46497/) | Yes/no | No | 13% Yes | 0.017 | -0.139 | 0.554 | 74.3 | 7.1 |
| [Question 46735](https://www.metaculus.com/questions/46479/) | Multiple choice | option 4 of 4 | 45% on the outcome | n/a | -0.799 | 0.588 | 39.6 | 2.7 |
| [Question 46887](https://www.metaculus.com/questions/46627/) | Multiple choice | option 2 of 4 | 42% on the outcome | n/a | -0.868 | 0.519 | 35.0 | 7.9 |
| [Question 46896](https://www.metaculus.com/questions/46636/) | Yes/no | No | 18% Yes | 0.032 | -0.198 | 0.495 | 67.1 | 17.7 |
| [Question 47016](https://www.metaculus.com/questions/46759/) | Discrete | above the upper bound | 5.7% beyond the bound | n/a | -2.867 | 0.129 | 6.1 | -21.2 |
| [Question 47020](https://www.metaculus.com/questions/46763/) | Discrete | 4.0 | 6.4% in the outcome's bin | n/a | -2.745 | 0.918 | 43.2 | 10.1 |
| [Question 47023](https://www.metaculus.com/questions/46766/) | Discrete | -29.3 | 1.2% in the outcome's bin | n/a | -4.398 | 0.724 | 33.8 | 10.7 |
| [Question 46505](https://www.metaculus.com/questions/46275/) | Discrete | 0.0 | 37.3% in the outcome's bin | n/a | -0.987 | 3.458 | 161.4 | 46.2 |
| [Question 47193](https://www.metaculus.com/questions/46939/) | Yes/no | No | 2% Yes | 0.000 | -0.020 | 0.673 | 91.3 | 9.2 |
| [Question 47204](https://www.metaculus.com/questions/46950/) | Discrete | 15.8 | 0.557% in the outcome's bin | n/a | -5.191 | -0.691 | -34.3 | -20.6 |
| [Question 47298](https://www.metaculus.com/questions/47047/) | Yes/no | No | 45% Yes | 0.203 | -0.598 | 0.095 | 13.7 | -2.8 |
| [Question 47300](https://www.metaculus.com/questions/47049/) | Yes/no | No | 18% Yes | 0.032 | -0.198 | 0.495 | 67.3 | 15.7 |
| [Question 47497](https://www.metaculus.com/questions/47251/) | Yes/no | Yes | 62% Yes | 0.144 | -0.478 | 0.215 | 28.9 | 22.8 |

Worst misses:

1. [Question 47204](https://www.metaculus.com/questions/46950/): 0.557% in the outcome's bin, outcome 15.8, log score -5.191. Cause: It anchored too heavily to one mid-December reading and underweighted how quickly a new low-cost model could lift DeepSeek’s request share.

### 1 January 2027

17 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46550](https://www.metaculus.com/questions/46322/) | Numeric | 16.1 | 0.986% in the outcome's bin | n/a | -4.619 | 0.784 | 36.6 | 25.6 |
| [Question 46663](https://www.metaculus.com/questions/46430/) | Discrete | 65.0 | 4.8% in the outcome's bin | n/a | -3.040 | 0.500 | 23.4 | -5.2 |
| [Question 46732](https://www.metaculus.com/questions/46476/) | Numeric | 20900000.0 | 0.661% in the outcome's bin | n/a | -5.019 | 0.385 | 5.2 | 4.0 |
| [Question 46734](https://www.metaculus.com/questions/46478/) | Numeric | 5.9 | 0.765% in the outcome's bin | n/a | -4.873 | 0.530 | 24.8 | 21.2 |
| [Question 47029](https://www.metaculus.com/questions/46772/) | Numeric | 255.01 | 0.423% in the outcome's bin | n/a | -5.465 | -0.061 | -2.8 | 0.7 |
| [Question 47063](https://www.metaculus.com/questions/46802/) | Yes/no | Yes | 35% Yes | 0.423 | -1.050 | -0.357 | -48.0 | -55.2 |
| [Question 47080](https://www.metaculus.com/questions/46822/) | Yes/no | Yes | 10% Yes | 0.810 | -2.303 | -1.609 | -217.5 | -54.5 |
| [Question 47081](https://www.metaculus.com/questions/46823/) | Numeric | 4.374 | 0.948% in the outcome's bin | n/a | -4.658 | 0.746 | 34.9 | 2.5 |
| [Question 47201](https://www.metaculus.com/questions/46947/) | Numeric | 2.785 | 0.077% in the outcome's bin | n/a | -7.171 | -1.767 | -83.3 | -100.8 |
| [Question 47294](https://www.metaculus.com/questions/47043/) | Discrete | 188.0 | 2.4% in the outcome's bin | n/a | -3.733 | 0.988 | 49.1 | 5.0 |
| [Question 47297](https://www.metaculus.com/questions/47046/) | Yes/no | Yes | 34% Yes | 0.436 | -1.079 | -0.386 | -55.3 | -30.8 |
| [Question 47498](https://www.metaculus.com/questions/47252/) | Numeric | 324.71 | 1.7% in the outcome's bin | n/a | -4.087 | 1.316 | 62.1 | 14.3 |
| [Question 47501](https://www.metaculus.com/questions/47255/) | Numeric | 7857.0 | 1% in the outcome's bin | n/a | -4.578 | 0.826 | 38.6 | 15.9 |
| [Question 47502](https://www.metaculus.com/questions/47256/) | Numeric | 33.11 | 1.1% in the outcome's bin | n/a | -4.548 | 0.856 | 40.0 | 47.0 |
| [Question 47504](https://www.metaculus.com/questions/47258/) | Yes/no | No | 7% Yes | 0.005 | -0.073 | 0.621 | 83.5 | 10.8 |
| [Question 47505](https://www.metaculus.com/questions/47259/) | Discrete | 73.6 | 1.5% in the outcome's bin | n/a | -4.226 | 0.961 | 45.0 | 4.5 |
| [Question 47506](https://www.metaculus.com/questions/47260/) | Discrete | 49.2 | 3.5% in the outcome's bin | n/a | -3.357 | 1.143 | 53.5 | 7.9 |

Worst misses:

1. [Question 47201](https://www.metaculus.com/questions/46947/): 0.077% in the outcome's bin, outcome 2.785, log score -7.171. Cause: The forecast underweighted the possibility of a sharp yield rebound, relying too heavily on recent declines and a near-term mean-reversion baseline.
2. [Question 47080](https://www.metaculus.com/questions/46822/): 10% Yes, outcome Yes, log score -2.303. Cause: It over-weighted the recent 28% plateau and downward trend, leaving too little probability for a sustained late-period polling rebound.
3. [Question 47297](https://www.metaculus.com/questions/47046/): 34% Yes, outcome Yes, log score -1.079. Cause: Overweighted the historical December decline and weak domestic data while underestimating the chance that production momentum and policy support would lift the reading.

### 31 December 2026

Nothing new resolved.

### 30 December 2026

13 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46583](https://www.metaculus.com/questions/46350/) | Numeric | 2862.0 | 0.336% in the outcome's bin | n/a | -5.696 | -0.292 | -13.7 | 10.0 |
| [Question 46731](https://www.metaculus.com/questions/46475/) | Yes/no | Yes | 17% Yes | 0.689 | -1.772 | -1.079 | -137.2 | -10.9 |
| [Question 47013](https://www.metaculus.com/questions/46756/) | Multiple choice | option 1 of 5 | 61% on the outcome | n/a | -0.494 | 1.115 | 65.0 | 71.7 |
| [Question 47079](https://www.metaculus.com/questions/46821/) | Yes/no | No | 58% Yes | 0.336 | -0.868 | -0.174 | -23.5 | -24.1 |
| [Question 47199](https://www.metaculus.com/questions/46945/) | Yes/no | No | 12% Yes | 0.014 | -0.128 | 0.565 | 42.8 | 17.5 |
| [Question 47183](https://www.metaculus.com/questions/46929/) | Numeric | above the upper bound | 5.7% beyond the bound | n/a | -2.867 | 0.129 | 4.7 | -25.1 |
| [Question 47184](https://www.metaculus.com/questions/46930/) | Discrete | 0.0 | 60.2% in the outcome's bin | n/a | -0.508 | 1.794 | 84.0 | 21.5 |
| [Question 47330](https://www.metaculus.com/questions/47079/) | Numeric | 872.5 | 0.948% in the outcome's bin | n/a | -4.658 | 0.746 | 37.0 | -7.5 |
| [Question 47337](https://www.metaculus.com/questions/47086/) | Yes/no | No | 25% Yes | 0.062 | -0.288 | 0.405 | 55.5 | 28.0 |
| [Question 47291](https://www.metaculus.com/questions/47040/) | Yes/no | Yes | 77% Yes | 0.053 | -0.261 | 0.432 | 61.9 | 28.0 |
| [Question 47493](https://www.metaculus.com/questions/47247/) | Yes/no | Yes | 54% Yes | 0.212 | -0.616 | 0.077 | 10.3 | 32.0 |
| [Question 47494](https://www.metaculus.com/questions/47248/) | Yes/no | No | 50% Yes | 0.250 | -0.693 | 0.000 | 0.0 | 18.5 |
| [Question 47495](https://www.metaculus.com/questions/47249/) | Yes/no | Yes | 41.5% Yes | 0.342 | -0.879 | -0.186 | -24.9 | -7.6 |

Worst misses:

1. [Question 46731](https://www.metaculus.com/questions/46475/): 17% Yes, outcome Yes, log score -1.772. Cause: The forecast overweighted holiday entertainment patterns and tentpole releases while underestimating the chance of a major news event driving views to an individual.
2. [Question 46583](https://www.metaculus.com/questions/46350/): 0.336% in the outcome's bin, outcome 2862.0, log score -5.696. Cause: It overweighted the recent slowdown and holiday risk, underestimating how quickly Tesla continued adding registered vehicles.
3. [Question 47495](https://www.metaculus.com/questions/47249/): 41.5% Yes, outcome Yes, log score -0.879. Cause: It over-weighted improving recent momentum and typical October seasonality, underestimating how a near-zero annual cushion made even a modest monthly dip sufficient.

### 28 December 2026

17 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 47014](https://www.metaculus.com/questions/46757/) | Multiple choice | option 4 of 6 | 9% on the outcome | n/a | -2.408 | -0.616 | -32.4 | 29.4 |
| [Question 47342](https://www.metaculus.com/questions/47091/) | Numeric | 1.4 | 3.7% in the outcome's bin | n/a | -3.284 | 2.066 | 97.9 | 30.0 |
| [Question 47349](https://www.metaculus.com/questions/47098/) | Yes/no | Yes | 33% Yes | 0.449 | -1.109 | -0.416 | -59.3 | 11.5 |
| [Question 47354](https://www.metaculus.com/questions/47103/) | Yes/no | Yes | 42% Yes | 0.336 | -0.868 | -0.174 | -23.8 | -6.6 |
| [Question 47356](https://www.metaculus.com/questions/47105/) | Yes/no | No | 40% Yes | 0.160 | -0.511 | 0.182 | 26.1 | 7.1 |
| [Question 47359](https://www.metaculus.com/questions/47108/) | Discrete | 5.0 | 7.3% in the outcome's bin | n/a | -2.623 | 0.472 | 22.9 | 7.7 |
| [Question 47360](https://www.metaculus.com/questions/47109/) | Discrete | 5.61 | 0.795% in the outcome's bin | n/a | -4.834 | 0.574 | 27.7 | -11.1 |
| [Question 47361](https://www.metaculus.com/questions/47110/) | Multiple choice | option 2 of 4 | 58% on the outcome | n/a | -0.545 | 0.842 | 58.5 | 23.0 |
| [Question 47363](https://www.metaculus.com/questions/47112/) | Discrete | 4.0 | 6.9% in the outcome's bin | n/a | -2.680 | -0.431 | -21.3 | -6.4 |
| [Question 47367](https://www.metaculus.com/questions/47116/) | Yes/no | No | 47% Yes | 0.221 | -0.635 | 0.058 | 7.9 | 0.4 |
| [Question 47370](https://www.metaculus.com/questions/47119/) | Yes/no | Yes | 55% Yes | 0.202 | -0.598 | 0.095 | 13.2 | 16.9 |
| [Question 47373](https://www.metaculus.com/questions/47122/) | Yes/no | Yes | 38% Yes | 0.384 | -0.968 | -0.274 | -39.1 | 27.4 |
| [Question 47374](https://www.metaculus.com/questions/47123/) | Yes/no | No | 30% Yes | 0.090 | -0.357 | 0.336 | 46.5 | 12.1 |
| [Question 47375](https://www.metaculus.com/questions/47124/) | Yes/no | No | 47% Yes | 0.221 | -0.635 | 0.058 | 8.4 | -26.3 |
| [Question 47376](https://www.metaculus.com/questions/47125/) | Yes/no | Yes | 33% Yes | 0.449 | -1.109 | -0.416 | -53.3 | 1.1 |
| [Question 47377](https://www.metaculus.com/questions/47126/) | Multiple choice | option 1 of 5 | 77% on the outcome | n/a | -0.261 | 1.348 | 83.1 | 10.8 |
| [Question 47378](https://www.metaculus.com/questions/47127/) | Yes/no | Yes | 52% Yes | 0.230 | -0.654 | 0.039 | 5.4 | -12.9 |

Worst misses:

1. [Question 47014](https://www.metaculus.com/questions/46757/): 9% on the outcome, outcome option 4 of 6, log score -2.408. Cause: It over-weighted the incumbent’s current lead and historical persistence, while underestimating the chance a rival’s late-year flagship would overtake it.
2. [Question 47363](https://www.metaculus.com/questions/47112/): 6.9% in the outcome's bin, outcome 4.0, log score -2.680. Cause: The forecast underweighted clustered attacks, leaving too little probability on a higher count despite recent evidence of incident clustering.
3. [Question 47349](https://www.metaculus.com/questions/47098/): 33% Yes, outcome Yes, log score -1.109. Cause: It overestimated how quickly the thin snowpack would melt and underweighted the chance that existing or new snow would persist through Christmas.

### 27 December 2026

41 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 47319](https://www.metaculus.com/questions/47068/) | Discrete | 34.0 | 11.2% in the outcome's bin | n/a | -2.185 | -0.001 | -0.0 | -1.5 |
| [Question 47320](https://www.metaculus.com/questions/47069/) | Numeric | 527.0 | 0.147% in the outcome's bin | n/a | -6.524 | -1.120 | -51.1 | -29.6 |
| [Question 47321](https://www.metaculus.com/questions/47070/) | Discrete | 85.0 | 1.9% in the outcome's bin | n/a | -3.965 | 0.755 | 37.2 | -2.6 |
| [Question 47322](https://www.metaculus.com/questions/47071/) | Yes/no | Yes | 61% Yes | 0.152 | -0.494 | 0.199 | 28.2 | -0.8 |
| [Question 47323](https://www.metaculus.com/questions/47072/) | Numeric | 1572.0 | 1.6% in the outcome's bin | n/a | -4.151 | 1.253 | 61.2 | 10.5 |
| [Question 47324](https://www.metaculus.com/questions/47073/) | Discrete | 25.0 | 5.8% in the outcome's bin | n/a | -2.850 | 0.346 | 17.0 | 27.6 |
| [Question 47325](https://www.metaculus.com/questions/47074/) | Multiple choice | option 2 of 4 | 78% on the outcome | n/a | -0.248 | 1.138 | 79.1 | 15.0 |
| [Question 47326](https://www.metaculus.com/questions/47075/) | Multiple choice | option 7 of 8 | 1% on the outcome | n/a | -4.605 | -2.526 | -119.5 | -67.4 |
| [Question 47327](https://www.metaculus.com/questions/47076/) | Numeric | 0.03164 | 1.4% in the outcome's bin | n/a | -4.282 | 1.121 | 53.3 | -4.8 |
| [Question 47328](https://www.metaculus.com/questions/47077/) | Discrete | above the upper bound | 5.7% beyond the bound | n/a | -2.867 | 0.129 | 6.3 | 22.4 |
| [Question 47329](https://www.metaculus.com/questions/47078/) | Numeric | 8.94 | 0.152% in the outcome's bin | n/a | -6.488 | -1.084 | -53.9 | -7.8 |
| [Question 47332](https://www.metaculus.com/questions/47081/) | Multiple choice | option 1 of 4 | 42% on the outcome | n/a | -0.868 | 0.519 | 36.0 | -2.5 |
| [Question 47331](https://www.metaculus.com/questions/47080/) | Discrete | 3.1 | 12.4% in the outcome's bin | n/a | -2.084 | 1.455 | 68.9 | 5.0 |
| [Question 47333](https://www.metaculus.com/questions/47082/) | Numeric | 90.8 | 0.81% in the outcome's bin | n/a | -4.816 | 0.588 | 29.0 | 4.0 |
| [Question 47334](https://www.metaculus.com/questions/47083/) | Discrete | 3.5 | 30.7% in the outcome's bin | n/a | -1.182 | 1.434 | 68.1 | 9.9 |
| [Question 47335](https://www.metaculus.com/questions/47084/) | Yes/no | Yes | 50% Yes | 0.250 | -0.693 | 0.000 | 0.0 | 15.0 |
| [Question 47336](https://www.metaculus.com/questions/47085/) | Yes/no | No | 21% Yes | 0.044 | -0.236 | 0.457 | 64.1 | 13.8 |
| [Question 47338](https://www.metaculus.com/questions/47087/) | Multiple choice | option 6 of 8 | 11% on the outcome | n/a | -2.207 | -0.128 | -5.9 | 19.7 |
| [Question 47339](https://www.metaculus.com/questions/47088/) | Yes/no | Yes | 78% Yes | 0.048 | -0.248 | 0.445 | 61.3 | 17.7 |
| [Question 47340](https://www.metaculus.com/questions/47089/) | Multiple choice | option 1 of 4 | 94.5% on the outcome | n/a | -0.056 | 1.330 | 94.6 | 10.7 |
| [Question 47341](https://www.metaculus.com/questions/47090/) | Numeric | 24.7 | 1.2% in the outcome's bin | n/a | -4.403 | 1.001 | 48.6 | 30.6 |
| [Question 47343](https://www.metaculus.com/questions/47092/) | Yes/no | Yes | 58% Yes | 0.176 | -0.545 | 0.148 | 20.8 | 1.7 |
| [Question 47344](https://www.metaculus.com/questions/47093/) | Yes/no | Yes | 65% Yes | 0.122 | -0.431 | 0.262 | 35.9 | 16.2 |
| [Question 47345](https://www.metaculus.com/questions/47094/) | Numeric | 52.97 | 0.661% in the outcome's bin | n/a | -5.019 | 0.385 | 19.1 | -3.2 |
| [Question 47346](https://www.metaculus.com/questions/47095/) | Yes/no | No | 34% Yes | 0.116 | -0.416 | 0.278 | 38.9 | 3.5 |
| [Question 47347](https://www.metaculus.com/questions/47096/) | Discrete | 7.0 | 14.3% in the outcome's bin | n/a | -1.944 | 0.880 | 43.0 | 19.1 |
| [Question 47350](https://www.metaculus.com/questions/47099/) | Numeric | 1.87 | 1.4% in the outcome's bin | n/a | -4.252 | 1.098 | 54.3 | 20.1 |
| [Question 47351](https://www.metaculus.com/questions/47100/) | Yes/no | No | 35% Yes | 0.122 | -0.431 | 0.262 | 36.3 | 31.1 |
| [Question 47352](https://www.metaculus.com/questions/47101/) | Yes/no | Yes | 37% Yes | 0.397 | -0.994 | -0.301 | -42.2 | -25.0 |
| [Question 47353](https://www.metaculus.com/questions/47102/) | Numeric | 13875.0 | 1.6% in the outcome's bin | n/a | -4.132 | 1.272 | 62.8 | 15.0 |
| [Question 47355](https://www.metaculus.com/questions/47104/) | Yes/no | No | 22% Yes | 0.048 | -0.248 | 0.445 | 63.4 | 11.2 |
| [Question 47358](https://www.metaculus.com/questions/47107/) | Yes/no | Yes | 24% Yes | 0.578 | -1.427 | -0.734 | -104.2 | -7.9 |
| [Question 47357](https://www.metaculus.com/questions/47106/) | Numeric | 49700.0 | 0.642% in the outcome's bin | n/a | -5.048 | 0.356 | 17.2 | -13.1 |
| [Question 47362](https://www.metaculus.com/questions/47111/) | Numeric | 42.46 | 1.6% in the outcome's bin | n/a | -4.160 | 1.244 | 60.5 | 10.3 |
| [Question 47364](https://www.metaculus.com/questions/47113/) | Discrete | 24.0 | 3.5% in the outcome's bin | n/a | -3.342 | 0.538 | 25.8 | -2.5 |
| [Question 47365](https://www.metaculus.com/questions/47114/) | Yes/no | No | 18% Yes | 0.032 | -0.198 | 0.495 | 69.9 | 11.2 |
| [Question 47366](https://www.metaculus.com/questions/47115/) | Discrete | 7.0 | 48.1% in the outcome's bin | n/a | -0.732 | 1.319 | 64.3 | 8.6 |
| [Question 47368](https://www.metaculus.com/questions/47117/) | Numeric | 74.0 | 1.1% in the outcome's bin | n/a | -4.544 | 0.805 | 39.9 | 5.2 |
| [Question 47369](https://www.metaculus.com/questions/47118/) | Yes/no | No | 40% Yes | 0.160 | -0.511 | 0.182 | 25.7 | 27.5 |
| [Question 47371](https://www.metaculus.com/questions/47120/) | Yes/no | No | 24% Yes | 0.058 | -0.274 | 0.419 | 57.6 | 2.9 |
| [Question 47372](https://www.metaculus.com/questions/47121/) | Discrete | 3.0 | 38.2% in the outcome's bin | n/a | -0.963 | 0.646 | 31.9 | 28.8 |

Worst misses:

1. [Question 47326](https://www.metaculus.com/questions/47075/): 1% on the outcome, outcome option 7 of 8, log score -4.605. Cause: Overweighted the incumbent’s persistence and stale leaderboard, while underestimating the chance that an OpenAI model would surge ahead before resolution.
2. [Question 47320](https://www.metaculus.com/questions/47069/): 0.147% in the outcome's bin, outcome 527.0, log score -6.524. Cause: It treated a low-yardage game as exceptionally unlikely, anchoring on average production and recent high totals while underweighting downside variance.
3. [Question 47329](https://www.metaculus.com/questions/47078/): 0.152% in the outcome's bin, outcome 8.94, log score -6.488. Cause: The forecast overestimated how quickly the flood pulse would decelerate, underweighting sustained upstream inflows and the chance of a near record crest.

### 26 December 2026

Nothing new resolved.

### 25 December 2026

4 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 47083](https://www.metaculus.com/questions/46825/) | Yes/no | Yes | 52% Yes | 0.230 | -0.654 | 0.039 | 5.3 | -4.6 |
| [Question 47191](https://www.metaculus.com/questions/46937/) | Numeric | 16.11 | 0.166% in the outcome's bin | n/a | -6.399 | -0.995 | -46.9 | -37.4 |
| [Question 47195](https://www.metaculus.com/questions/46941/) | Numeric | 83.211 | 2.9% in the outcome's bin | n/a | -3.540 | 1.864 | 87.9 | 24.4 |
| [Question 47220](https://www.metaculus.com/questions/46966/) | Yes/no | Yes | 76% Yes | 0.058 | -0.274 | 0.419 | 56.9 | 20.1 |

Worst misses:

1. [Question 47191](https://www.metaculus.com/questions/46937/): 0.166% in the outcome's bin, outcome 16.11, log score -6.399. Cause: It underestimated how strongly continued watershed inflows and rainfall could sustain the lake’s rise beyond the assumed seasonal slowdown.

### 24 December 2026

Nothing new resolved.

### 23 December 2026

5 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 47012](https://www.metaculus.com/questions/46755/) | Numeric | 78001145.0 | 1.4% in the outcome's bin | n/a | -4.238 | 1.165 | 54.7 | 6.0 |
| [Question 46240](https://www.metaculus.com/questions/46014/) | Discrete | 4.98 | 1.6% in the outcome's bin | n/a | -4.160 | 1.244 | 63.2 | 9.9 |
| [Question 47075](https://www.metaculus.com/questions/46817/) | Yes/no | Yes | 32% Yes | 0.462 | -1.139 | -0.446 | -60.2 | -35.4 |
| [Question 47076](https://www.metaculus.com/questions/46818/) | Multiple choice | option 4 of 5 | 20% on the outcome | n/a | -1.609 | 0.000 | 0.0 | 70.1 |
| [Question 47089](https://www.metaculus.com/questions/46831/) | Yes/no | No | 2% Yes | 0.000 | -0.020 | 0.673 | 91.3 | 12.5 |

Worst misses:

1. [Question 47075](https://www.metaculus.com/questions/46817/): 32% Yes, outcome Yes, log score -1.139. Cause: It over-weighted a temporary price stall and crude linked floor, underestimating how seasonal weakness and continued declines could push prices below the threshold.

### 22 December 2026

10 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 47030](https://www.metaculus.com/questions/46773/) | Yes/no | Yes | 40% Yes | 0.360 | -0.916 | -0.223 | -30.1 | -38.8 |
| [Question 47055](https://www.metaculus.com/questions/46010/) | Discrete | 3.65 | 1.1% in the outcome's bin | n/a | -4.509 | 1.303 | 57.4 | -5.2 |
| [Question 46246](https://www.metaculus.com/questions/46015/) | Numeric | 27.95 | 1.2% in the outcome's bin | n/a | -4.410 | 0.993 | 36.7 | 16.5 |
| [Question 46234](https://www.metaculus.com/questions/46013/) | Numeric | 1.26 | 0.642% in the outcome's bin | n/a | -5.048 | 0.356 | 29.0 | 13.6 |
| [Question 46228](https://www.metaculus.com/questions/46012/) | Numeric | 4.08 | 0.581% in the outcome's bin | n/a | -5.148 | 0.255 | 5.7 | 6.2 |
| [Question 46222](https://www.metaculus.com/questions/46011/) | Numeric | 2.838 | 0.118% in the outcome's bin | n/a | -6.742 | -1.339 | -72.3 | -49.6 |
| [Question 47168](https://www.metaculus.com/questions/46914/) | Discrete | 3.65 | 0.939% in the outcome's bin | n/a | -4.669 | 1.144 | 53.6 | 8.1 |
| [Question 47077](https://www.metaculus.com/questions/46819/) | Numeric | 370.0 | 0.555% in the outcome's bin | n/a | -5.194 | 0.209 | 8.6 | -7.1 |
| [Question 47087](https://www.metaculus.com/questions/46829/) | Multiple choice | option 2 of 3 | 24% on the outcome | n/a | -1.427 | -0.329 | -28.2 | 12.6 |
| [Question 47293](https://www.metaculus.com/questions/47042/) | Discrete | 85.6 | 1.1% in the outcome's bin | n/a | -4.553 | 0.751 | 37.2 | -1.5 |

Worst misses:

1. [Question 46222](https://www.metaculus.com/questions/46011/): 0.118% in the outcome's bin, outcome 2.838, log score -6.742. Cause: The forecast likely understated the chance of a sharp Nasdaq relative rally, concentrating too much probability near zero.
2. [Question 47087](https://www.metaculus.com/questions/46829/): 24% on the outcome, outcome option 2 of 3, log score -1.427. Cause: It overestimated the chance that a site amendment would delay the decision and underestimated the risk of another CRL from unresolved manufacturing and inspection issues.
3. [Question 47030](https://www.metaculus.com/questions/46773/): 40% Yes, outcome Yes, log score -0.916. Cause: The forecast over-weighted cautious tracking and the competing film’s IMAX impact, while underestimating the exceptional demand signaled by presales and industry projections.

### 21 December 2026

2 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46504](https://www.metaculus.com/questions/46274/) | Discrete | 98.0 | 3.4% in the outcome's bin | n/a | -3.387 | -0.291 | -13.5 | -44.2 |
| [Question 46897](https://www.metaculus.com/questions/46637/) | Multiple choice | option 1 of 6 | 62% on the outcome | n/a | -0.478 | 1.314 | 68.8 | 72.6 |

Worst misses:

1. [Question 46504](https://www.metaculus.com/questions/46274/): 3.4% in the outcome's bin, outcome 98.0, log score -3.387. Cause: The forecast underestimated the chance of near perfect critical consensus, leaving too little probability in the extreme upper tail.

### 20 December 2026

3 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46210](https://www.metaculus.com/questions/46008/) | Numeric | 2.285 | 0.736% in the outcome's bin | n/a | -4.911 | 0.493 | 26.1 | 4.3 |
| [Question 46204](https://www.metaculus.com/questions/46007/) | Numeric | -3.46 | 0.948% in the outcome's bin | n/a | -4.658 | 0.746 | 38.8 | -2.6 |
| [Question 47292](https://www.metaculus.com/questions/47041/) | Multiple choice | option 2 of 5 | 37% on the outcome | n/a | -0.994 | 0.615 | 38.0 | -7.2 |

No misses: every forecast did at least as well as a uniform one.

### 19 December 2026

2 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 47011](https://www.metaculus.com/questions/46754/) | Numeric | 52763000000.0 | 0.719% in the outcome's bin | n/a | -4.935 | 0.468 | 22.0 | 6.0 |
| [Question 47189](https://www.metaculus.com/questions/46935/) | Discrete | 0.37 | 3.4% in the outcome's bin | n/a | -3.373 | 1.347 | 63.5 | 7.7 |

No misses: every forecast did at least as well as a uniform one.

### 18 December 2026

3 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46729](https://www.metaculus.com/questions/46473/) | Discrete | 4.0 | 18.3% in the outcome's bin | n/a | -1.699 | 0.431 | 17.9 | 34.6 |
| [Question 47190](https://www.metaculus.com/questions/46936/) | Yes/no | No | 28% Yes | 0.078 | -0.329 | 0.365 | 49.6 | 13.0 |
| [Question 47192](https://www.metaculus.com/questions/46938/) | Yes/no | Yes | 71% Yes | 0.084 | -0.342 | 0.351 | 31.5 | 1.4 |

No misses: every forecast did at least as well as a uniform one.

### 17 December 2026

1 newly resolved question.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 47196](https://www.metaculus.com/questions/46942/) | Yes/no | Yes | 48% Yes | 0.270 | -0.734 | -0.041 | -1.9 | -4.2 |

Worst misses:

1. [Question 47196](https://www.metaculus.com/questions/46942/): 48% Yes, outcome Yes, log score -0.734. Cause: It underweighted how strongly the early December attack surge would persist, assuming the burst was more likely to fade before the forecast week.

### 16 December 2026

6 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46580](https://www.metaculus.com/questions/46347/) | Multiple choice | option 6 of 7 | 38% on the outcome | n/a | -0.968 | 0.978 | 40.8 | -15.4 |
| [Question 46719](https://www.metaculus.com/questions/46463/) | Discrete | 11.0 | 12.6% in the outcome's bin | n/a | -2.070 | 0.808 | 37.8 | 0.0 |
| [Question 46884](https://www.metaculus.com/questions/46624/) | Yes/no | No | 38% Yes | 0.144 | -0.478 | 0.215 | 29.1 | -7.8 |
| [Question 47073](https://www.metaculus.com/questions/46815/) | Numeric | 17.12 | 0.555% in the outcome's bin | n/a | -5.194 | 0.209 | 9.8 | -0.9 |
| [Question 47074](https://www.metaculus.com/questions/46816/) | Numeric | below the lower bound | 32.2% beyond the bound | n/a | -1.133 | 1.862 | 87.2 | 81.1 |
| [Question 47188](https://www.metaculus.com/questions/46934/) | Yes/no | Yes | 24% Yes | 0.578 | -1.427 | -0.734 | -99.6 | -27.4 |

Worst misses:

1. [Question 47188](https://www.metaculus.com/questions/46934/): 24% Yes, outcome Yes, log score -1.427. Cause: It over-weighted the shorter month and recent declines, underestimating how ordinary fluctuations could keep encounters above the threshold.

Stopped early: a request failed (ReadTimeout). 8 of 171 posts were checked and nothing was retried; the rest wait for the next morning.

### 14 December 2026

37 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 47104](https://www.metaculus.com/questions/46846/) | Discrete | 0.0 | 62.5% in the outcome's bin | n/a | -0.469 | 1.610 | 62.3 | 13.6 |
| [Question 47103](https://www.metaculus.com/questions/46845/) | Numeric | 19.6 | 1.4% in the outcome's bin | n/a | -4.288 | 1.010 | 31.0 | -3.3 |
| [Question 47102](https://www.metaculus.com/questions/46844/) | Discrete | 12.0 | 1.5% in the outcome's bin | n/a | -4.209 | 0.291 | 6.6 | -3.1 |
| [Question 47101](https://www.metaculus.com/questions/46843/) | Yes/no | No | 50% Yes | 0.250 | -0.693 | 0.000 | 0.0 | 5.9 |
| [Question 47100](https://www.metaculus.com/questions/46842/) | Yes/no | No | 40% Yes | 0.160 | -0.511 | 0.182 | 10.3 | 6.9 |
| [Question 47099](https://www.metaculus.com/questions/46841/) | Numeric | 13037.0 | 1.3% in the outcome's bin | n/a | -4.353 | 1.051 | 14.5 | 0.6 |
| [Question 47098](https://www.metaculus.com/questions/46840/) | Yes/no | No | 23% Yes | 0.053 | -0.261 | 0.432 | 12.0 | 3.1 |
| [Question 47097](https://www.metaculus.com/questions/46839/) | Numeric | 3229.0 | 0.948% in the outcome's bin | n/a | -4.658 | 0.746 | 6.5 | 0.7 |
| [Question 47096](https://www.metaculus.com/questions/46838/) | Discrete | 2.03 | 1.3% in the outcome's bin | n/a | -4.374 | 0.873 | 4.3 | 0.0 |
| [Question 47095](https://www.metaculus.com/questions/46837/) | Numeric | 182.6 | 0.656% in the outcome's bin | n/a | -5.027 | 0.377 | 0.8 | 0.4 |
| [Question 47094](https://www.metaculus.com/questions/46836/) | Yes/no | Yes | 24% Yes | 0.578 | -1.427 | -0.734 | -0.5 | -0.1 |
| [Question 47106](https://www.metaculus.com/questions/46848/) | Numeric | 83.4 | 0.865% in the outcome's bin | n/a | -4.750 | 0.653 | 30.8 | -12.5 |
| [Question 47110](https://www.metaculus.com/questions/46852/) | Yes/no | No | 39% Yes | 0.152 | -0.494 | 0.199 | 28.1 | 5.1 |
| [Question 47109](https://www.metaculus.com/questions/46851/) | Discrete | 110.0 | 0.345% in the outcome's bin | n/a | -5.669 | -0.260 | -10.8 | -4.7 |
| [Question 47108](https://www.metaculus.com/questions/46850/) | Yes/no | No | 40% Yes | 0.160 | -0.511 | 0.182 | 20.7 | 3.0 |
| [Question 47107](https://www.metaculus.com/questions/46849/) | Numeric | 144.8 | 0.948% in the outcome's bin | n/a | -4.658 | 0.746 | 18.6 | 3.2 |
| [Question 47105](https://www.metaculus.com/questions/46847/) | Discrete | 0.36 | 3.8% in the outcome's bin | n/a | -3.277 | 0.939 | 4.3 | 2.1 |
| [Question 47112](https://www.metaculus.com/questions/46854/) | Yes/no | No | 60% Yes | 0.360 | -0.916 | -0.223 | -30.6 | -9.0 |
| [Question 47111](https://www.metaculus.com/questions/46853/) | Discrete | 69.0 | 0.969% in the outcome's bin | n/a | -4.637 | 0.432 | 19.7 | -2.6 |
| [Question 47113](https://www.metaculus.com/questions/46855/) | Numeric | 3.2 | 1.6% in the outcome's bin | n/a | -4.112 | 1.292 | 63.8 | 6.4 |
| [Question 47117](https://www.metaculus.com/questions/46859/) | Numeric | 158.0 | 2% in the outcome's bin | n/a | -3.901 | 1.448 | 72.0 | 15.6 |
| [Question 47115](https://www.metaculus.com/questions/46857/) | Numeric | 940.0 | 1% in the outcome's bin | n/a | -4.566 | 0.838 | 39.9 | 13.5 |
| [Question 47114](https://www.metaculus.com/questions/46856/) | Discrete | 0.0 | 28.4% in the outcome's bin | n/a | -1.258 | 1.191 | 52.9 | -5.5 |
| [Question 47119](https://www.metaculus.com/questions/46861/) | Yes/no | No | 22% Yes | 0.048 | -0.248 | 0.445 | 58.1 | 5.3 |
| [Question 47121](https://www.metaculus.com/questions/46863/) | Multiple choice | option 1 of 4 | 42% on the outcome | n/a | -0.868 | 0.519 | 34.5 | 18.5 |
| [Question 47125](https://www.metaculus.com/questions/46867/) | Discrete | 0.0 | 12.8% in the outcome's bin | n/a | -2.056 | 0.447 | 21.6 | -0.9 |
| [Question 47123](https://www.metaculus.com/questions/46865/) | Discrete | 1.0 | 31.4% in the outcome's bin | n/a | -1.159 | 0.839 | 37.4 | 2.2 |
| [Question 47127](https://www.metaculus.com/questions/46869/) | Yes/no | No | 35% Yes | 0.122 | -0.431 | 0.262 | 34.1 | 13.9 |
| [Question 47129](https://www.metaculus.com/questions/46871/) | Discrete | 8.06 | 0.2% in the outcome's bin | n/a | -6.216 | -1.315 | -58.4 | 9.1 |
| [Question 47131](https://www.metaculus.com/questions/46873/) | Numeric | 2.097 | 1.7% in the outcome's bin | n/a | -4.104 | 1.300 | 61.2 | 15.7 |
| [Question 47133](https://www.metaculus.com/questions/46875/) | Yes/no | Yes | 20% Yes | 0.640 | -1.609 | -0.916 | -127.5 | -57.8 |
| [Question 47135](https://www.metaculus.com/questions/46877/) | Numeric | 1680.0 | 1.1% in the outcome's bin | n/a | -4.508 | 0.895 | 41.4 | -2.2 |
| [Question 47156](https://www.metaculus.com/questions/46898/) | Multiple choice | option 4 of 4 | 41% on the outcome | n/a | -0.892 | 0.495 | 22.2 | -2.7 |
| [Question 47157](https://www.metaculus.com/questions/46899/) | Yes/no | No | 15% Yes | 0.022 | -0.163 | 0.531 | 57.8 | 7.1 |
| [Question 47158](https://www.metaculus.com/questions/46900/) | Multiple choice | option 1 of 6 | 29% on the outcome | n/a | -1.238 | 0.554 | 29.1 | 7.0 |
| [Question 47159](https://www.metaculus.com/questions/46901/) | Yes/no | No | 18% Yes | 0.032 | -0.198 | 0.495 | 69.7 | 25.1 |
| [Question 47160](https://www.metaculus.com/questions/46902/) | Yes/no | Yes | 19% Yes | 0.656 | -1.661 | -0.968 | -136.9 | -35.9 |

Worst misses:

1. [Question 47129](https://www.metaculus.com/questions/46871/): 0.2% in the outcome's bin, outcome 8.06, log score -6.216. Cause: The forecast underweighted how severely refinery outages and constrained export routes could force upstream shut ins, leaving November production far below its persistence based estimate.
2. [Question 47160](https://www.metaculus.com/questions/46902/): 19% Yes, outcome Yes, log score -1.661. Cause: The forecast underestimated how the unresolved Iran war dispute and tight late Friday deadline could prevent a funding deal from being signed in time.
3. [Question 47133](https://www.metaculus.com/questions/46875/): 20% Yes, outcome Yes, log score -1.609. Cause: It underestimated the chance that trading would be halted before prices fell, leaving the previous above-threshold closing price to determine the outcome.

### 13 December 2026

2 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 47008](https://www.metaculus.com/questions/46751/) | Yes/no | Yes | 61% Yes | 0.152 | -0.494 | 0.199 | 26.9 | 10.1 |
| [Question 47064](https://www.metaculus.com/questions/46803/) | Multiple choice | option 1 of 7 | 16.5% on the outcome | n/a | -1.801 | 0.145 | 6.9 | 12.0 |

No misses: every forecast did at least as well as a uniform one.

### 12 December 2026

6 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46581](https://www.metaculus.com/questions/46348/) | Yes/no | Yes | 30% Yes | 0.490 | -1.204 | -0.511 | -69.2 | -32.7 |
| [Question 46886](https://www.metaculus.com/questions/46626/) | Multiple choice | option 3 of 5 | 34% on the outcome | n/a | -1.079 | 0.531 | 30.9 | 17.2 |
| [Question 47009](https://www.metaculus.com/questions/46752/) | Discrete | 3.22 | 1.4% in the outcome's bin | n/a | -4.245 | 1.567 | 73.6 | 22.1 |
| [Question 47026](https://www.metaculus.com/questions/46769/) | Yes/no | Yes | 60% Yes | 0.160 | -0.511 | 0.182 | 24.6 | 40.5 |
| [Question 47072](https://www.metaculus.com/questions/46814/) | Multiple choice | option 1 of 5 | 53% on the outcome | n/a | -0.635 | 0.975 | 56.7 | 24.0 |
| [Question 47065](https://www.metaculus.com/questions/46804/) | Multiple choice | option 5 of 6 | 16% on the outcome | n/a | -1.833 | -0.041 | -2.1 | -9.1 |

Worst misses:

1. [Question 46581](https://www.metaculus.com/questions/46348/): 30% Yes, outcome Yes, log score -1.204. Cause: It underestimated how likely budget negotiations were to require a constitutional workaround.
2. [Question 47065](https://www.metaculus.com/questions/46804/): 16% on the outcome, outcome option 5 of 6, log score -1.833. Cause: It overweighted historical win averages and anticipated competition, underestimating how strongly GTA VI’s dominance could translate into a broad sweep.

### 11 December 2026

Nothing new resolved.

### 10 December 2026

Nothing new resolved.

### 9 December 2026

1 newly resolved question.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 47071](https://www.metaculus.com/questions/46813/) | Multiple choice | option 4 of 7 | 36% on the outcome | n/a | -1.022 | 0.924 | 44.4 | 23.3 |

No misses: every forecast did at least as well as a uniform one.

### 8 December 2026

2 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46215](https://www.metaculus.com/questions/46010/) | Discrete | 3.55 | 1.2% in the outcome's bin | n/a | -4.406 | 0.997 | 21.2 | -10.6 |
| [Question 46239](https://www.metaculus.com/questions/46014/) | Discrete | 5.01 | 1.2% in the outcome's bin | n/a | -4.441 | 0.962 | 44.1 | -13.3 |

No misses: every forecast did at least as well as a uniform one.

### 7 December 2026

4 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46724](https://www.metaculus.com/questions/46468/) | Multiple choice | option 2 of 5 | 25% on the outcome | n/a | -1.386 | 0.223 | 13.0 | -0.2 |
| [Question 46727](https://www.metaculus.com/questions/46471/) | Discrete | 2.15 | 0.217% in the outcome's bin | n/a | -6.131 | -0.957 | -13.0 | -26.0 |
| [Question 46728](https://www.metaculus.com/questions/46472/) | Discrete | above the upper bound | 5.7% beyond the bound | n/a | -2.867 | 0.129 | 4.1 | 18.6 |
| [Question 46245](https://www.metaculus.com/questions/46015/) | Numeric | 35.08 | 1.2% in the outcome's bin | n/a | -4.441 | 0.962 | -48.2 | -25.5 |

Worst misses:

1. [Question 46727](https://www.metaculus.com/questions/46471/): 0.217% in the outcome's bin, outcome 2.15, log score -6.131. Cause: It overestimated November warming and treated the outlook as more reliable than it was, while keeping too little probability on a lower SON average.

### 6 December 2026

6 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46723](https://www.metaculus.com/questions/46467/) | Discrete | 14.0 | 3.2% in the outcome's bin | n/a | -3.457 | 0.838 | 39.3 | 22.3 |
| [Question 46233](https://www.metaculus.com/questions/46013/) | Numeric | above the upper bound | 5.7% beyond the bound | n/a | -2.867 | 0.129 | 6.4 | 39.7 |
| [Question 46227](https://www.metaculus.com/questions/46012/) | Numeric | 9.79 | 0.336% in the outcome's bin | n/a | -5.696 | -0.292 | -13.1 | 6.1 |
| [Question 46221](https://www.metaculus.com/questions/46011/) | Numeric | 1.873 | 0.447% in the outcome's bin | n/a | -5.410 | -0.006 | 15.6 | 18.1 |
| [Question 46209](https://www.metaculus.com/questions/46008/) | Numeric | 2.285 | 0.642% in the outcome's bin | n/a | -5.048 | 0.356 | 18.2 | -3.3 |
| [Question 46203](https://www.metaculus.com/questions/46007/) | Numeric | -6.32 | 0.913% in the outcome's bin | n/a | -4.696 | 0.708 | 35.9 | 18.1 |

Worst misses:

1. [Question 46227](https://www.metaculus.com/questions/46012/): 0.336% in the outcome's bin, outcome 9.79, log score -5.696. Cause: The forecast likely underweighted large relative moves, leaving Nvidia’s outperformance of Apple far out in the predicted tail.
2. [Question 46221](https://www.metaculus.com/questions/46011/): 0.447% in the outcome's bin, outcome 1.873, log score -5.410. Cause: The forecast underestimated the chance of a sizable period of Nasdaq outperformance over the S&P 500.

### 5 December 2026

2 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46752](https://www.metaculus.com/questions/46496/) | Discrete | -6000.0 | 0.146% in the outcome's bin | n/a | -6.530 | -1.126 | -38.8 | -11.2 |
| [Question 46814](https://www.metaculus.com/questions/46552/) | Yes/no | No | 3% Yes | 0.001 | -0.030 | 0.663 | 89.3 | 36.3 |

Worst misses:

1. [Question 46752](https://www.metaculus.com/questions/46496/): 0.146% in the outcome's bin, outcome -6000.0, log score -6.530. Cause: The forecast over-weighted recent hiring momentum and low layoffs, leaving too little probability for a volatile downside surprise.

### 4 December 2026

3 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46882](https://www.metaculus.com/questions/46622/) | Multiple choice | option 4 of 5 | 23% on the outcome | n/a | -1.470 | 0.140 | 7.2 | 21.1 |
| [Question 46883](https://www.metaculus.com/questions/46623/) | Discrete | 2.47 | 0.326% in the outcome's bin | n/a | -5.726 | 0.086 | 4.3 | 13.0 |
| [Question 47010](https://www.metaculus.com/questions/46753/) | Yes/no | Yes | 35% Yes | 0.423 | -1.050 | -0.357 | -48.4 | -31.6 |

Worst misses:

1. [Question 47010](https://www.metaculus.com/questions/46753/): 35% Yes, outcome Yes, log score -1.050. Cause: It over-weighted sparse public updates and broader restart delays, underestimating how quickly fuel loading could resume and finish after the assembly was recovered.

### 3 December 2026

14 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46570](https://www.metaculus.com/questions/46337/) | Discrete | below the lower bound | 5.7% beyond the bound | n/a | -2.867 | 0.129 | 6.0 | -27.9 |
| [Question 46571](https://www.metaculus.com/questions/46338/) | Multiple choice | option 3 of 4 | 46% on the outcome | n/a | -0.777 | 0.610 | 41.1 | 21.9 |
| [Question 46573](https://www.metaculus.com/questions/46340/) | Numeric | 1041.35 | 0.127% in the outcome's bin | n/a | -6.668 | -1.264 | -59.1 | -21.6 |
| [Question 46574](https://www.metaculus.com/questions/46341/) | Multiple choice | option 5 of 5 | 20% on the outcome | n/a | -1.609 | 0.000 | 0.0 | 15.3 |
| [Question 46575](https://www.metaculus.com/questions/46342/) | Numeric | 3.96 | 0.073% in the outcome's bin | n/a | -7.217 | -1.813 | -84.8 | -14.4 |
| [Question 46576](https://www.metaculus.com/questions/46343/) | Multiple choice | option 1 of 6 | 50% on the outcome | n/a | -0.693 | 1.099 | 50.5 | 12.7 |
| [Question 46577](https://www.metaculus.com/questions/46344/) | Multiple choice | option 3 of 5 | 60% on the outcome | n/a | -0.511 | 1.099 | 63.7 | 34.9 |
| [Question 46578](https://www.metaculus.com/questions/46345/) | Numeric | 24.7 | 0.752% in the outcome's bin | n/a | -4.891 | 0.513 | 1.9 | 0.8 |
| [Question 46706](https://www.metaculus.com/questions/46449/) | Discrete | 15.6 | 4.7% in the outcome's bin | n/a | -3.059 | 1.157 | 54.1 | 6.2 |
| [Question 46569](https://www.metaculus.com/questions/46336/) | Numeric | 9.474 | 0.104% in the outcome's bin | n/a | -6.871 | -1.467 | -45.3 | -39.2 |
| [Question 46721](https://www.metaculus.com/questions/46465/) | Numeric | 6.587 | 2.3% in the outcome's bin | n/a | -3.761 | 1.643 | 77.0 | 13.3 |
| [Question 46722](https://www.metaculus.com/questions/46466/) | Numeric | 52983.24 | 1.2% in the outcome's bin | n/a | -4.424 | 0.980 | 46.0 | 22.4 |
| [Question 46725](https://www.metaculus.com/questions/46469/) | Multiple choice | option 3 of 4 | 27% on the outcome | n/a | -1.309 | 0.077 | 5.2 | -19.1 |
| [Question 47027](https://www.metaculus.com/questions/46770/) | Multiple choice | option 1 of 3 | 76% on the outcome | n/a | -0.274 | 0.824 | 70.4 | -3.7 |

Worst misses:

1. [Question 46575](https://www.metaculus.com/questions/46342/): 0.073% in the outcome's bin, outcome 3.96, log score -7.217. Cause: The forecast overtrusted the recent recession and understated how quickly rainy season inflows could drive a sharp rebound.
2. [Question 46569](https://www.metaculus.com/questions/46336/): 0.104% in the outcome's bin, outcome 9.474, log score -6.871. Cause: The forecast over-relied on Adobe’s cautious guidance and underestimated the chance that actual spending would substantially exceed its projection.
3. [Question 46573](https://www.metaculus.com/questions/46340/): 0.127% in the outcome's bin, outcome 1041.35, log score -6.668. Cause: The forecast overanchored on projections and typical seasonal changes, underestimating late November inflows or operational shifts that could lift the reservoir.

### 1 December 2026

Nothing new resolved.

### 30 November 2026

2 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46878](https://www.metaculus.com/questions/46618/) | Discrete | 2.0 | 63.9% in the outcome's bin | n/a | -0.447 | 1.214 | 56.6 | 8.6 |
| [Question 46879](https://www.metaculus.com/questions/46619/) | Numeric | 7.868 | 1.1% in the outcome's bin | n/a | -4.522 | 0.881 | 39.9 | 10.7 |

No misses: every forecast did at least as well as a uniform one.

### 29 November 2026

29 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46821](https://www.metaculus.com/questions/46561/) | Yes/no | No | 67% Yes | 0.449 | -1.109 | -0.416 | -57.9 | 2.3 |
| [Question 46823](https://www.metaculus.com/questions/46563/) | Numeric | 10.59 | 0.087% in the outcome's bin | n/a | -7.046 | -1.642 | -78.3 | -25.5 |
| [Question 46822](https://www.metaculus.com/questions/46562/) | Discrete | 14.0 | 2.7% in the outcome's bin | n/a | -3.614 | 1.455 | 68.3 | 14.6 |
| [Question 46824](https://www.metaculus.com/questions/46564/) | Discrete | 0.72 | 1.9% in the outcome's bin | n/a | -3.958 | 0.542 | 24.8 | -6.0 |
| [Question 46827](https://www.metaculus.com/questions/46567/) | Numeric | 176800.0 | 0.857% in the outcome's bin | n/a | -4.760 | 0.644 | 31.8 | -1.9 |
| [Question 46828](https://www.metaculus.com/questions/46568/) | Yes/no | No | 55% Yes | 0.303 | -0.799 | -0.105 | -13.9 | 4.1 |
| [Question 46826](https://www.metaculus.com/questions/46566/) | Yes/no | Yes | 88% Yes | 0.014 | -0.128 | 0.565 | 67.8 | 47.4 |
| [Question 46830](https://www.metaculus.com/questions/46570/) | Multiple choice | option 3 of 3 | 41% on the outcome | n/a | -0.892 | 0.207 | 18.6 | 7.6 |
| [Question 46829](https://www.metaculus.com/questions/46569/) | Yes/no | Yes | 72% Yes | 0.078 | -0.329 | 0.365 | 47.9 | 3.1 |
| [Question 46831](https://www.metaculus.com/questions/46571/) | Multiple choice | option 1 of 4 | 26% on the outcome | n/a | -1.347 | 0.039 | 2.5 | -12.1 |
| [Question 46832](https://www.metaculus.com/questions/46572/) | Discrete | 2.9 | 1.4% in the outcome's bin | n/a | -4.257 | -1.444 | -65.1 | -71.2 |
| [Question 46835](https://www.metaculus.com/questions/46575/) | Yes/no | No | 13% Yes | 0.017 | -0.139 | 0.554 | 77.7 | 16.9 |
| [Question 46834](https://www.metaculus.com/questions/46574/) | Yes/no | No | 22% Yes | 0.048 | -0.248 | 0.445 | 60.7 | 6.4 |
| [Question 46836](https://www.metaculus.com/questions/46576/) | Numeric | 24130.0 | 0.698% in the outcome's bin | n/a | -4.965 | 0.439 | 20.9 | -9.0 |
| [Question 46860](https://www.metaculus.com/questions/46600/) | Discrete | 6600000.0 | 31.1% in the outcome's bin | n/a | -1.166 | 1.504 | 14.2 | 2.1 |
| [Question 46859](https://www.metaculus.com/questions/46599/) | Yes/no | No | 42% Yes | 0.176 | -0.545 | 0.148 | 0.0 | -0.0 |
| [Question 46861](https://www.metaculus.com/questions/46601/) | Yes/no | No | 16% Yes | 0.026 | -0.174 | 0.519 | 71.3 | 8.2 |
| [Question 46862](https://www.metaculus.com/questions/46602/) | Numeric | 150.5 | 1.2% in the outcome's bin | n/a | -4.464 | 0.939 | 45.4 | -5.3 |
| [Question 46863](https://www.metaculus.com/questions/46603/) | Yes/no | No | 57% Yes | 0.325 | -0.844 | -0.151 | -19.2 | 7.7 |
| [Question 46864](https://www.metaculus.com/questions/46604/) | Numeric | 155.0 | 1.9% in the outcome's bin | n/a | -3.969 | 1.380 | 65.8 | 17.0 |
| [Question 46865](https://www.metaculus.com/questions/46605/) | Numeric | 6870.0 | 1.3% in the outcome's bin | n/a | -4.326 | 1.077 | 50.9 | 3.4 |
| [Question 46866](https://www.metaculus.com/questions/46606/) | Discrete | 12.0 | 4.7% in the outcome's bin | n/a | -3.064 | 1.398 | 62.4 | 10.9 |
| [Question 46867](https://www.metaculus.com/questions/46607/) | Numeric | 91.9 | 1.4% in the outcome's bin | n/a | -4.300 | 1.104 | 53.1 | 10.6 |
| [Question 46868](https://www.metaculus.com/questions/46608/) | Yes/no | No | 15% Yes | 0.022 | -0.163 | 0.531 | 71.4 | 9.1 |
| [Question 46869](https://www.metaculus.com/questions/46609/) | Numeric | 6039.0 | 1.2% in the outcome's bin | n/a | -4.441 | 0.962 | 45.9 | 13.3 |
| [Question 46870](https://www.metaculus.com/questions/46610/) | Yes/no | No | 34% Yes | 0.116 | -0.416 | 0.278 | 37.7 | 31.1 |
| [Question 46871](https://www.metaculus.com/questions/46611/) | Yes/no | No | 42% Yes | 0.176 | -0.545 | 0.148 | 19.6 | 3.2 |
| [Question 46877](https://www.metaculus.com/questions/46617/) | Numeric | 106380.0 | 0.408% in the outcome's bin | n/a | -5.502 | -0.098 | -4.7 | -16.7 |
| [Question 46881](https://www.metaculus.com/questions/46621/) | Multiple choice | option 3 of 10 | 7% on the outcome | n/a | -2.664 | -0.362 | -4.2 | -6.7 |

Worst misses:

1. [Question 46823](https://www.metaculus.com/questions/46563/): 0.087% in the outcome's bin, outcome 10.59, log score -7.046. Cause: The forecast likely underweighted the chance of a large upward move in a volatile stock over the long horizon.
2. [Question 46832](https://www.metaculus.com/questions/46572/): 1.4% in the outcome's bin, outcome 2.9, log score -4.257. Cause: The forecast underestimated the persistence of Tokyo’s underlying inflation and assigned too little probability to an upside surprise.
3. [Question 46821](https://www.metaculus.com/questions/46561/): 67% Yes, outcome No, log score -1.109. Cause: It overestimated the likelihood of an in person visit and underweighted the possibility of remote or absent participation.

Left out: 1 annulled.

### 28 November 2026

3 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46584](https://www.metaculus.com/questions/46351/) | Yes/no | Yes | 86% Yes | 0.020 | -0.151 | 0.542 | 73.2 | -2.5 |
| [Question 46825](https://www.metaculus.com/questions/46565/) | Yes/no | Yes | 72% Yes | 0.078 | -0.329 | 0.365 | 47.6 | 3.6 |
| [Question 46833](https://www.metaculus.com/questions/46573/) | Yes/no | Yes | 22% Yes | 0.608 | -1.514 | -0.821 | -110.7 | -6.2 |

Worst misses:

1. [Question 46833](https://www.metaculus.com/questions/46573/): 22% Yes, outcome Yes, log score -1.514. Cause: The forecast likely underestimated the chance that electoral reform negotiations would bring a PASO suspension to the floor and secure Senate approval.

### 27 November 2026

Nothing new resolved.

### 26 November 2026

Nothing new resolved.

### 25 November 2026

8 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46525](https://www.metaculus.com/questions/46295/) | Yes/no | Yes | 18% Yes | 0.672 | -1.715 | -1.022 | -134.0 | -44.1 |
| [Question 46244](https://www.metaculus.com/questions/46015/) | Numeric | 40.03 | 0.093% in the outcome's bin | n/a | -6.980 | -1.576 | -69.5 | -3.1 |
| [Question 46238](https://www.metaculus.com/questions/46014/) | Discrete | 4.92 | 1.4% in the outcome's bin | n/a | -4.238 | 1.165 | 51.7 | -2.9 |
| [Question 46232](https://www.metaculus.com/questions/46013/) | Numeric | below the lower bound | 5.7% beyond the bound | n/a | -2.867 | 0.129 | 5.1 | 41.8 |
| [Question 46226](https://www.metaculus.com/questions/46012/) | Numeric | below the lower bound | 5.7% beyond the bound | n/a | -2.867 | 0.129 | 5.1 | 20.6 |
| [Question 46220](https://www.metaculus.com/questions/46011/) | Numeric | -0.923 | 0.736% in the outcome's bin | n/a | -4.911 | 0.493 | 26.8 | 4.6 |
| [Question 46709](https://www.metaculus.com/questions/46010/) | Discrete | 3.76 | 0.534% in the outcome's bin | n/a | -5.232 | 0.398 | 11.2 | -0.3 |
| [Question 46586](https://www.metaculus.com/questions/46353/) | Yes/no | Yes | 45% Yes | 0.303 | -0.799 | -0.105 | -14.3 | 31.8 |

Worst misses:

1. [Question 46244](https://www.metaculus.com/questions/46015/): 0.093% in the outcome's bin, outcome 40.03, log score -6.980. Cause: The forecast underweighted the possibility of a sharp volatility spike, placing the observed peak near its extreme upper tail.
2. [Question 46525](https://www.metaculus.com/questions/46295/): 18% Yes, outcome Yes, log score -1.715. Cause: It overestimated how slowly the active cases would proceed and underweighted the chance that a December hearing would produce another conviction.
3. [Question 46586](https://www.metaculus.com/questions/46353/): 45% Yes, outcome Yes, log score -0.799. Cause: It overestimated Hungary’s review delay and political sensitivities, while underestimating how quickly negotiated signoff could unlock approval.

### 24 November 2026

4 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46208](https://www.metaculus.com/questions/46008/) | Numeric | -7.421 | 0.139% in the outcome's bin | n/a | -6.578 | -1.175 | -44.2 | -8.5 |
| [Question 46202](https://www.metaculus.com/questions/46007/) | Numeric | -1.23 | 1.1% in the outcome's bin | n/a | -4.556 | 0.848 | 33.2 | 6.0 |
| [Question 46568](https://www.metaculus.com/questions/46335/) | Yes/no | Yes | 59% Yes | 0.168 | -0.528 | 0.166 | 22.2 | -2.8 |
| [Question 46585](https://www.metaculus.com/questions/46352/) | Yes/no | Yes | 90% Yes | 0.010 | -0.105 | 0.588 | 79.4 | 26.7 |

Worst misses:

1. [Question 46208](https://www.metaculus.com/questions/46008/): 0.139% in the outcome's bin, outcome -7.421, log score -6.578. Cause: The forecast underestimated the chance and magnitude of a sharp relative decline in gold versus equities, leaving the realized loss beyond its lower-tail range.

### 23 November 2026

Nothing new resolved.

### 22 November 2026

Nothing new resolved.

### 21 November 2026

Nothing new resolved.

### 20 November 2026

3 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46661](https://www.metaculus.com/questions/46428/) | Yes/no | Yes | 58% Yes | 0.176 | -0.545 | 0.148 | 11.8 | -6.8 |
| [Question 46707](https://www.metaculus.com/questions/46450/) | Multiple choice | option 2 of 5 | 44% on the outcome | n/a | -0.821 | 0.788 | 45.9 | 13.1 |
| [Question 46726](https://www.metaculus.com/questions/46470/) | Yes/no | No | 31% Yes | 0.096 | -0.371 | 0.322 | 12.6 | 12.7 |

No misses: every forecast did at least as well as a uniform one.

### 19 November 2026

Nothing new resolved.

### 18 November 2026

5 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46248](https://www.metaculus.com/questions/46016/) | Discrete | 130.0 | 4.9% in the outcome's bin | n/a | -3.011 | -0.015 | 1.7 | 1.2 |
| [Question 46249](https://www.metaculus.com/questions/46016/) | Discrete | 71.5 | 9.3% in the outcome's bin | n/a | -2.372 | 1.447 | 9.8 | 5.9 |
| [Question 46250](https://www.metaculus.com/questions/46016/) | Discrete | 11.0 | 0.942% in the outcome's bin | n/a | -4.665 | -1.669 | -25.1 | 2.0 |
| [Question 46279](https://www.metaculus.com/questions/46006/) | Numeric | 115844000000.0 | 0.451% in the outcome's bin | n/a | -5.402 | 0.002 | -7.4 | 7.3 |
| [Question 46199](https://www.metaculus.com/questions/45995/) | Discrete | 2.7 | 0.736% in the outcome's bin | n/a | -4.911 | 0.493 | 16.7 | 3.4 |

Worst misses:

1. [Question 46250](https://www.metaculus.com/questions/46016/): 0.942% in the outcome's bin, outcome 11.0, log score -4.665. Cause: The forecast underestimated continued spending growth, placing its upper range below the higher-than-expected guidance.
2. [Question 46248](https://www.metaculus.com/questions/46016/): 4.9% in the outcome's bin, outcome 130.0, log score -3.011. Cause: Unknown (not reviewed)

1 of the causes were withheld because they repeated the question's own words.

### 17 November 2026

Nothing new resolved.

### 16 November 2026

Nothing new resolved.

### 15 November 2026

7 newly resolved questions.

| Question | Type | Outcome | Our forecast | Brier | Log score | Above uniform | Metaculus baseline | Metaculus peer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Question 46654](https://www.metaculus.com/questions/46421/) | Discrete | 1.14 | 5% in the outcome's bin | n/a | -3.001 | 0.149 | 2.4 | 5.6 |
| [Question 46655](https://www.metaculus.com/questions/46422/) | Numeric | -9.21 | 1.6% in the outcome's bin | n/a | -4.112 | 1.291 | 62.6 | 45.1 |
| [Question 46656](https://www.metaculus.com/questions/46423/) | Yes/no | No | 40% Yes | 0.160 | -0.511 | 0.182 | 24.3 | -1.0 |
| [Question 46657](https://www.metaculus.com/questions/46424/) | Discrete | 73.0 | 0.066% in the outcome's bin | n/a | -7.323 | -2.254 | -108.1 | -50.6 |
| [Question 46658](https://www.metaculus.com/questions/46425/) | Yes/no | No | 24% Yes | 0.058 | -0.274 | 0.419 | 53.9 | -3.9 |
| [Question 46659](https://www.metaculus.com/questions/46426/) | Yes/no | Yes | 71% Yes | 0.084 | -0.342 | 0.351 | 50.0 | 7.9 |
| [Question 46660](https://www.metaculus.com/questions/46427/) | Yes/no | No | 17% Yes | 0.029 | -0.186 | 0.507 | 69.4 | 3.9 |

Worst misses:

1. [Question 46657](https://www.metaculus.com/questions/46424/): 0.066% in the outcome's bin, outcome 73.0, log score -7.323. Cause: It treated a sharp price squeeze as a remote tail, underestimating how quickly disease driven supply losses and holiday demand could lift prices.

### 14 November 2026

Nothing new resolved.

### 13 November 2026

Nothing new resolved.

### 12 November 2026

Nothing new resolved.

### 11 November 2026

Nothing new resolved.

### 10 November 2026

Nothing new resolved.

### 9 November 2026

Nothing new resolved.

### 8 November 2026

Nothing new resolved.

### 7 November 2026

Nothing new resolved.

### 6 November 2026

Nothing new resolved.

### 5 November 2026

Nothing new resolved.
