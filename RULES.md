# Rules for the test

Written 27 Nov 2026, before any forecast for a day after 30 Apr 2026 was made or looked at. This file is never
edited. A change after this point is a new dated section at the bottom, and results are then shown both ways.

## What was seen before

Everything up to 30 Apr 2026 was used to build and try the models (results/explore). From that we already know:
LEAR beats "yesterday" by 10-30% on most series; the regime models do not beat LEAR on average; the 3-state model
beats the 2-state one on CRPS; on mFRR up (DK1, DK2) the regime models had the best CRPS; LEAR-X did not beat LEAR;
the combination beat LEAR on MSE; LEAR earned the battery the same as yesterday; fitted to Oct 2025 and tried on
Nov 2025-Apr 2026, the battery term helped aFRR down and had the expected negative sign on FCR-D. All in
results/explore. Monthly mean prices up to Oct 2026 were looked at in an earlier cannibalisation sketch (another
project); no forecast for a day after 30 Apr 2026 was looked at.

## Test window

Target days 1 May 2026 to 25 Nov 2026, Danish dates. Data: the files downloaded on 26 Nov 2026 (the same files
used in exploration; every series has all 24 hours on 25 Nov). Run once with the code at the commit that adds
this file. Models refit on 1 May, 1 Jul and 1 Oct with the 365 days before; a forecast
for day D only uses prices up to D-1 and demand for D (known at 07:15 on D-1).

## Series (30)

aFRR up and aFRR down in DK1, DK2, FI, NO1-NO5, SE1-SE4; mFRR up DK1 and DK2; FCR-N, FCR-D up, FCR-D down (one
Nordic price, SE3 series); FCR DK1.

## Models (11, nothing added after this)

yesterday, last week, 7-day mean, LEAR, LEAR-X, two-part, regime, regime tvtp, regime 3, LEAR + regime, and the
combination (mean of LEAR, regime 3 and 7-day mean; quantiles averaged). Settings as in `src/models.py` at this
commit.

## Scores

RMSE (the mean is what a battery plans on) and CRPS (from the 5%-95% quantiles, 2 x mean pinball loss). Two-part
has no CRPS. Only hours where every model has a forecast count.

Pooled tests: each series' daily loss is divided by "yesterday"'s mean loss on that series, then averaged over the
30 series for each day, so correlated areas count once per day. Diebold-Mariano on those daily values, Newey-West
with 7 lags, one-sided, 5%.

## Questions

| | Question | a vs b | Loss | Counts as yes if |
|---|---|---|---|---|
| Q1 | Does the benchmark beat naive? | LEAR vs yesterday | MSE and CRPS | pooled DM p < 0.05 |
| Q2 (main) | Does a regime model beat the benchmark? | regime 3 vs LEAR, LEAR + regime vs LEAR | CRPS | Holm-adjusted p < 0.05 for either |
| Q3 | Regime on mFRR (seen in exploration, a check) | regime 3 vs LEAR, 2 mFRR series | CRPS | p < 0.05 |
| Q4 | Do outside inputs help? | LEAR-X vs LEAR | CRPS and MSE | p < 0.05 |
| Q5 | Does combining help? | combination vs LEAR | CRPS and MSE | p < 0.05 |

Also reported, not tested as questions: per-series DM with Holm over the 30 series, the model confidence set (10%,
range statistic, 7-day blocks, 2000 draws) per group (aFRR, mFRR, FCR-N/D, FCR DK1), and how often the real
price falls inside the 50% and 90% bands.

## Battery money

1 MW / 2 MWh, 90% round trip, state of charge 1 MWh at the start and end of each day. Endurance: FCR-N 1 h,
FCR-D 20 min, aFRR 1 h, mFRR 1 h, FCR DK1 30 min. DK1: FCR, aFRR up/down, mFRR up. DK2: FCR-N/D, aFRR up/down, mFRR
up. SE3, SE4: FCR-N/D, aFRR up/down. NO2: aFRR up/down. At 07:15 on D-1 the battery picks reserve MW per hour from
each model's forecast, with D-1's day-ahead price as its day-ahead guess; then it trades day-ahead on D's real
prices around those reserves. Paid real prices, always accepted (pay-as-cleared), no activation energy. So the
euros are upper bounds; the ranking of models is the result.

Q6: does LEAR earn more than yesterday? Daily euros per area divided by perfect foresight's mean, averaged over the
5 areas per day, pooled DM, p < 0.05. Euros per MW-year and share of perfect foresight are reported for every
model.

## Batteries and prices

Daily log price per product (areas averaged) on day-ahead level and spread (Nordic mean), weekday, calendar month,
the market rule steps in `src/batteries.py` (sources in `sources/rule_changes.csv`), and log battery MW: Swedish batteries
prequalified for FCR-D up, the TSOs' year-end points 2020-2025 in `sources/battery_mw.csv`, straight lines between
them, flat after 31 Dec 2025 (no official point since). Fit up to 30 Apr 2026, forecast the
test days with and without the battery term (real battery MW: a forecast given batteries).

Q7: does the battery term forecast better? Per product, DM on daily squared errors, p < 0.05. Expected: a negative
battery effect for FCR-D up and down. The static FCR-D up cap from Sep 2026 falls in the test window and cannot be
fitted; FCR-D up is also reported for May-Aug only.

## What is not done

No tuning after this. No model, series, window or loss added or dropped. A bug fix gets a dated section here and
both results are shown.

## 27 Nov 2026, after the test ran: one series breaks the pooled scaling

Found after the locked run (commit ca296ee), not a code bug. In the test window aFRR down DK1 fell to about
0.02 EUR/MW per hour and 81% of its hours equal the day before. "Yesterday"'s loss there is close to 0, so every
other model's small errors become ratios of 10-25 and that one series outweighs the other 29 in the pooled tests.

Both are reported. The locked result is `results/test/questions.csv`; the same tests without aFRR down DK1 are
`results/test/questions_drop.csv` (`python src/evaluate.py test drop`). Per-series tests, battery money and the
battery effect test do not use the pooled scaling and are unchanged. Only the series is dropped; nothing else.

## Round 2, written 27 Nov 2026 before any round 2 model was run on the test window

Every model from the DK1 model comparison (dk1-model-comparison), run on the same 30 series, the same test window
(1 May to 25 Nov 2026) and scored the same way as round 1. Unlike round 1, the test window is not blind: round 1's
results on it are known. A live test (below) is the blind check.

Models, all of them, none picked:
- BMT-X: boosting with multiple testing (Kapetanios, Sarafidis and Ventouri), one model per hour, p = 0.05, in R
  (dk1-price-forecasting R/bmt.R).
- XGBoost-X: one model for all hours, R xgboost with the DK1 settings (learning rate 0.05, depth 6, min child
  weight 10, subsample 0.8, colsample 0.8, 500 rounds).
- R network: two layers (192, 96), dropout 0.2, Huber loss, AdamW, early stopping, 3 seeds, base R (R/dnn.R).
- PyTorch network, PyTorch warm start, PyTorch distribution (Johnson SU): the three bakeoff networks with the
  settings frozen in bakeoff/chosen_mlp.json, chosen_skip.json, chosen_jsu.json. Not retuned on reserve prices.
- Chronos-2: pretrained, no training, 12 weeks of hourly prices; for D: demand, weekday, hour; past only: the
  day-ahead price and the other areas' prices.
- TabPFN v2: pretrained table model, one table per day (hour, prices 1, 2, 3 and 7 days before, demand, day-ahead
  and other areas the day before, weekday). Training rows: the last 365 days, or fewer if a smoke test on
  exploration days shows it is too slow; the number is fixed below before the test run.
- Checks, not candidates: Chronos-2 on prices only (what the inputs add), and Timestral (Mistral, released 11 Nov
  2026, after the test window, so it may have seen it in training; shown, kept out of every combination and test).

Inputs: the same as LEAR-X (prices 1, 2 and 7 days before, weekday, demand for D, the day-ahead prices and spread
the day before, the other areas' prices the day before). Targets in asinh. Models refit on 1 May, 1 Jul and 1 Oct
with the 365 days before; the warm-start networks are also updated with each new day. Forecasts start 3 Apr 2026
so that point models have 28 days of their own errors before 1 May; days before 1 May are not scored.

Distributions: Chronos-2, TabPFN, Timestral and the Johnson SU network give quantiles. For the others the 5%-95%
quantiles come from the model's own asinh errors over the last 28 days (all hours), and the point forecast is the
mean over that spread, so every model gives a mean and a CRPS the same way.

Questions (pooled scaling as round 1; main result without aFRR down DK1, see the section above; locked scaling
also shown):
- R2-Q1: does any round 2 candidate beat LEAR? Each of the 8 candidates vs LEAR, pooled DM on CRPS and on MSE,
  Holm over the 8.
- R2-Q2: does an equal average of all candidates and round 1 models (except the naive ones, two-part and
  Timestral) beat round 1's combination? Pooled DM, CRPS and MSE.
- Model confidence set per group over all models (round 1 and 2), CRPS and MSE, 10%.
- Battery money for every model, as round 1.
Everything also rerun in R (r/check.R) and reported per series.

Live test: every candidate saved each morning before the auctions from the first day the workflow runs, judged on
1 Jun 2027 with the same questions. Until then round 2 is a backtest on a seen window, and is reported as such.

### 27 Nov 2026, TabPFN fixed after the smoke test, before it ran on the test window
On this laptop TabPFN took 712 s for one series and one day with 365 training days (about 58 days of computing for
all series), and about 25 s with 28 days (about 40 hours). So TabPFN uses the last 28 days as training rows and
forecasts every 7th day from 3 Apr 2026 (3 Apr, 10 Apr, ...), the same days for every series. It is scored only
against the other models on those same days, and it is left out of the equal average of all models (R2-Q2), which
needs every day. Nothing else changes.

## Round 3, written 27 Nov 2026 before it ran: offered volumes

Public offered volumes exist only for FCR (no aFRR capacity offers are published anywhere in the Nordics):
Svenska kraftnat's hourly offered FCR volumes (SE + DK2 providers, 2020 to 14 Apr 2026, then discontinued) and
Fingrid's hourly bids received, volumes bought and prices in the Finnish FCR hourly market (FCR-N 285/316/317,
FCR-D up 286/315/318, FCR-D down 282/281/283; to Nov 2026). Already looked at before writing this: quarterly
means of the Finnish prices, bids, volumes and their ratio, the hourly correlation of the log offer ratio with the
log price (-0.4 to -0.6), and the Swedish offer ratio by quarter (1.5-3, falling slightly while prices fell).

R3-Q1, forecasting (Finnish FCR-N, FCR-D up, FCR-D down; test 1 May to 25 Nov 2026; same setup as round 1):
LEAR (own prices, weekday; no demand: Finland's bought volume for D is not known ahead) against LEAR-S, which adds
the day before's bids, volume bought and log offer ratio per hour (known at 07:15 on D-1). Also yesterday and the
7-day mean. Pooled DM over the 3 series, CRPS and MSE, LEAR-S better at p < 0.05.

R3-Q2, prices and competition: daily log price per product on the same-day log offer ratio, day-ahead level and
spread, weekday, month and the rule steps (as Q7). Finland: fit to 30 Apr 2026, forecast the test days with the
real ratio and without it, DM on squared errors, p < 0.05; Newey-West (7 lags) error for the ratio coefficient.
Sweden: the offered series ends 14 Apr 2026, so only the fit up to then is reported (coefficient and Newey-West
error), no test. This explains prices; it is not a forecast made before the auction.

### 27 Nov 2026, after round 2 ran: the Johnson SU network's tails
Found after the run, not a code bug. On a few days the Johnson SU network's 5% or 95% quantile is 1e4 to 1e23
EUR or more (0.005% of its quantiles, mostly aFRR up), from very heavy fitted tails turned back from asinh. Those
values swamp the equal average of all models (R2-Q2). The locked R2-Q2 stays as run. Also shown, as a check and not
a question: the same average without the Johnson SU network. Nothing else changes.

## Live test, written 28 Nov 2026 before the first live forecast

The blind check of round 2. Every model from rounds 1 and 2, made each morning for the next day and saved in
`forecasts/live/` before the auctions. A saved forecast is never changed; a missed day stays missing.

- Target days: from 30 Nov 2026 (made on 29 Nov) to 31 May 2027. Judged on 1 Jun 2027.
- When: GitHub Actions from about 03:00 Danish time on D-1. Only forecasts committed before 07:15 Danish time on
  D-1 count. The run only uses data with dates up to D-1, even if a later run could see more.
- Models: the 11 of round 1, the 8 round 2 candidates, and the checks Chronos-2 on prices only and Timestral
  (released before the live test, so here it is clean; still a check). Code: this repo as it is at the first live
  forecast (a later change gets a dated section), and dk1-price-forecasting at a08cf339 (BMT, the R network, the
  PyTorch networks).
- Refit on the first live day and on 1 Jan, 1 Apr, 1 Jul and 1 Oct, each with the 365 days before. The warm-start
  networks are also updated every day, the plain one only on fit days. TabPFN every 7th day on the round 2 grid
  (4 Dec 2026, 11 Dec, ...), 28 training days. Fitted models are kept between runs in the GitHub cache; if one is
  lost it is refit on the same fit day from the same data (the warm-start networks replay their daily updates).
- Demand for D: what is published at run time. If D's demand is not out yet, D-1's is used. In the backtests D's
  published demand was used; for aFRR and DK1 FCR it is the same as D-1's on 79-100% of days, for mFRR and FCR-N/D
  it moves (on 20-45% of days unchanged), so the live test also shows whether that mattered.
- Point models' quantiles: their own live asinh errors over the last 28 days (as round 2), from the 8th live day.
  Only hours where every model has a forecast count, so CRPS starts once every model has 7 days of errors.
- Questions: Q1-Q5 of round 1 and R2-Q1, R2-Q2 of round 2, scored as there (pooled, without aFRR down DK1, locked
  scaling also shown), plus battery money. TabPFN on its own days.

## Live test, changed 1 Dec 2026, before the first live forecast

Nothing had been saved when this was written. 30 Nov, 1 Dec and 2 Dec 2026 were missed, because GitHub started the
runs 8 to 14 hours late. Found while fixing that, all before any live forecast existed:

- The early FCR auction (FCR-N, FCR-D up and FCR-D down) closes at 00:30 on D-1 (Svenska kraftnat's terms for FCR,
  annex 2, 3.5.1). A run at 03:00 comes after it.
- The download stopped at the hour of the run, so at 03:00 most of D-1's prices would have been missing.
- The old day-ahead file would have come back empty from 5 Dec 2026 and stopped the run.
- Git ignored the folder the forecasts are saved in.

Changed:

- Time: the run for D starts from 15:00 Danish time on D-2, when everything dated D-1 is out, and at the latest 06:30
  on D-1. It still only uses data dated up to D-1, the same as at 03:00.
- What counts: FCR-N, FCR-D up and FCR-D down only if saved before 00:25 on D-1, the other 27 series if saved before
  07:10. `forecasts/live/saved.csv` says when each day was saved.
- The run waits until every series and day-ahead area has D-1, but not past 21:00. If a model fails before 22:00 the
  run is tried once more, then what is there is saved for good.
- Target days: from the first one saved, 3 Dec 2026 at the earliest, to 31 May 2027. The first fit day stays 30 Nov.
- A missed day stays missing in the test. It may be made afterwards from what was known then: saved apart in
  `forecasts/backfill`, starred on the page and never scored.
- The Johnson SU network is scored on its own quantiles, as the round 2 rules say (next section).

Models, series, questions, scaling and the judging day (1 Jun 2027) are as before. Scored by `src/live_eval.py`, which
gives the backtest's numbers when it is fed the backtest's forecasts.

## Backtests, written 1 Dec 2026

- Look-ahead, found 28 Nov 2026 after rounds 1 and 2 ran: the backtests used D's published demand, which for mFRR and
  FCR-N/D is not out before the auctions. Rerun with D-1's demand (`NO_LOOKAHEAD=1`): results/test_nla for round 1,
  results/round2_nla for BMT-X, XGBoost-X, the R network and Chronos-2. The locked results stay, both are shown.
- "07:15 on D-1" was too late for FCR-N and FCR-D. The forecasts don't change: D-1's prices, the last thing they use,
  are out by 15:00 on D-2.
- The Johnson SU network was scored in round 2 as a point model with its own past errors, not on its own quantiles as
  the rules say. Fixed in `src/round2_eval.py`. results/round2 stays as it was run.
- Placebo for Q7, after the fact (`src/placebo.py`, results/placebo): battery MW follows a straight line (correlation
  0.99), a line does as well for FCR-N and FCR-D up, and the mean of the last 28 days beats the battery model on all
  three products. So Q7 does not show an effect of batteries.
- Every model without look-ahead is rerun on GitHub (`backtest.yml`, results/all_nla), the PyTorch networks, TabPFN and
  Timestral for the first time. The window is known by now, so this is not a blind test. The live test is.

## Live test, changed 4 Dec 2026: a check on the aFRR data

On 2 or 3 December 2026 Energinet changed its aFRR history (AfrrReservesNordic) from late July 2025 to 16 January
2026. In the new numbers the volume bought over all areas is 5 to 9 times the need, and the Finnish prices no longer
match Fingrid's own (before the change they did, in 99.9% of hours). The live run downloads fresh data each day, so
the refit on 1 January 2027 would learn from those hours. No live forecast so far used them: the models in use were
fitted on 1 December 2026, from data downloaded before the change, and a forecast looks back at most about 90 days.

Changed: `src/panel.py`, which builds the table every run reads, leaves out the aFRR prices and volumes bought, in all
areas, in any hour where the volume bought over all areas is more than twice the need, up or down (need above 0). In
the data downloaded on 26 November 2026 no hour is left out this way, so the backtest is unchanged. The need is
published from 21 August 2025, so earlier hours are not checked. Each run prints the hours it leaves out.

Models, series, questions, scoring and the judging day (1 Jun 2027) are as before.

## Live test, changed 4 Dec 2026: the old aFRR numbers put back

A full compare shows the change covers every hour from 4 July 2025 22:00 to 16 January 2026 22:00 UTC (4,705 hours,
all 12 areas): prices and volumes bought, not the need. The check above misses the hours before the need is
published and the hours that stay under twice the need.

The copy of AfrrReservesNordic downloaded on 26 November 2026 matches, in those hours, what each TSO publishes
itself: Fingrid's prices for FI, Svenska kraftnät's prices and volumes for SE1 to SE4, Statnett's for NO1 to NO5,
and the ENTSO-E platform for DK1 and DK2 (all but 6 hours, where ENTSO-E holds two versions). The change had
started by 1 December 2026 16:35 UTC: the data behind the models in use had other prices in 3.6% of the hours it
holds from this span. So the section above is wrong on one point: those models, fitted on 1 December, saw some of
the changed prices. They stay as they are.

Changed: `src/download.py` puts back, for those hours, the 26 November copy, kept as a file on the release
`afrr-2026-11-26`. Each run prints how many rows it put back and how many differ from Energinet's. The check in
`src/panel.py` stays; with the copy in place it leaves no hour out.

Models, series, questions, scoring and the judging day (1 Jun 2027) are as before.

## Live test, changed 6 Dec 2026: no last day

The live forecasts keep running each day with no last day, and they are not scored on 1 Jun 2027. The paper shows
their record so far. Changed: `src/gate.py` has no end date, `page.yml` no longer scores the live test, and
`src/live_eval.py` scores the days there are.
