# Day 1 of a new season

A checklist for the first day of a new FutureEval season. A new season is a
change of repository variables (season.py), never a code change.

1. Set the season variables (Settings, Secrets and variables, Actions,
   Variables):
   - `GLASS_EARTH_SEASON_TOURNAMENT`: the new bot tournament, by its number
     or its slug (for example `spring-futureeval-2027`).
   - `GLASS_EARTH_PRIZE_VALUES`: the new slug's prize pool over its planned
     question count (for example `spring-futureeval-2027=50000/350`).
   - `GLASS_EARTH_MARKET_PULSE_TOURNAMENT`: the new quarter's Market Pulse,
     if `GLASS_EARTH_MARKET_PULSE` is true.
   - `GLASS_EARTH_MINIBENCH_TOURNAMENT`: leave unset unless MiniBench's slug
     changes.
2. Run the "Day-1 listing test" workflow by hand (Actions, Day-1 listing
   test, Run workflow). It calls no model, posts nothing and spends nothing.
   It fails when a listing fails, when the season tournament has no open
   question, when a season question has no prize value, or when the
   tournament's newest open question opened more than 7 days ago (the
   setting most likely still names last season). Fix what it names and run
   it again until it passes.
3. Check the credit. Each forecasting run's log says what is left on the
   OpenRouter key; it warns under US$5, and it raises the credit_runway alert
   (once a UTC day) when the credit covers under 14 days at the last 7 days'
   spending. Top up the key before it runs short.
4. Watch the first scheduled run after the change: its "Questions:" line
   should show season questions posted, and its "Alerts:" line should hold
   nothing new about the season (season_empty, no_prize_value).
5. To go back, restore the old values of the variables changed in step 1.
