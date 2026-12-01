# Forecasting Nordic reserve capacity prices: regimes, benchmarks and batteries

Old draft: the numbers are from the runs with look-ahead, and the battery part does not hold (RULES.md, 1 Dec 2026).
The [dashboard](https://jacobazu.github.io/nordic-reserve-regimes/) has the current ones.

Draft, 28 Nov 2026. Working title. Round 1: the locked test run (results/test, rules commit ca296ee). Round 2
(results/round2) and round 3 (results/round3) were written down in RULES.md before they ran, but round 2 runs on a
window whose round 1 results were known; a live test (judged 1 Jun 2027) is the blind check.

## 1. Introduction

Batteries now earn most of their money in the Nordic reserve markets, not from day-ahead trading. Their owners have
to decide each morning which reserves to offer for the next day, before those prices are known. Yet there is no
published day-ahead forecast of Nordic reserve capacity prices across products: Nordic work is either week-ahead
FCR-N only (Hameed et al., 2022) or optimisation with perfect foresight (Mirzaei Alavijeh et al., 2025), and the
closest forecasting papers are German and give point forecasts only (Kraft et al., 2020; Bezold et al., 2025).

These prices spike and switch between calm and stressed periods, which makes Markov regime switching the natural
candidate (Huisman and Mahieu, 2003; Mount et al., 2006). On spot prices the evidence that regime models forecast
better is mixed (Kosater and Mosler, 2006; Misiorek et al., 2006). We test them against the LEAR benchmark (Lago
et al., 2021) on 30 Nordic series, with the test window fixed in advance.

Contributions: (1) a benchmark for day-ahead point and probabilistic forecasts of aFRR, mFRR, FCR-N, FCR-D and DK1
FCR capacity prices; (2) a fair, pre-registered test of four regime-switching models; (3) the value of each
forecast to a battery that stacks reserves and day-ahead trading; (4) a first estimate of how much battery entry
explains the fall in Nordic FCR-D prices, judged by whether it improves out-of-sample forecasts; (5) every model
from a DK1 day-ahead model comparison run on the same series, including two pretrained time series models; (6) what
public offered volumes add, for the FCR markets where they exist.

## 2. Markets and data

- aFRR capacity: common Nordic market from 7/8 Dec 2022 (marginal pricing, daily D-1), 12 bidding zones; DK1 has its
  own daily market from 1 Oct 2024. mFRR capacity: DK1 and DK2 from 2023, common Nordic market from 19 Nov 2024.
  FCR-N and FCR-D (up from before 2022, down from 1 Jan 2022): the D-1 early auction; Svenska kraftnat moved from
  pay-as-bid to marginal pricing on 1 Feb 2024. DK1 FCR: the continental FCR cooperation, marginal pricing.
- Hourly prices from Energi Data Service (Energinet), 2022 to 25 Nov 2026. Day-ahead prices for DK1, DK2, NO2, SE3,
  SE4. Battery MW: the Nordic TSOs' year-end figures for batteries prequalified per product (2020-2024) and
  Svenska kraftnat's balancing market outlook for Q4 2025. Market rule dates from the TSOs (sources/rule_changes.csv).
- aFRR hours with nothing bought before Jul 2024 show a price of 0 and are left out.

## 3. Forecast setup

Forecast made at 07:15 on D-1 for the 24 hours of D: D-1's prices are known, D's demand is announced. Models refit
every quarter on the 365 days before. Exploration: target days 2024 to 30 Apr 2026. Test: 1 May to 25 Nov 2026,
run once under rules committed before the run (RULES.md).

Models:
- Naive: yesterday, last week, mean of the last 7 days.
- LEAR: one lasso per hour on asinh prices (inputs D-1, D-2, D-7, weekday, demand), AIC; mean back-transform.
- LEAR-X: LEAR plus D-1 day-ahead prices and spread and the other areas' D-1 prices.
- Two-part: logistic chance of a spike (price over 3 x the 28-day median) times spike and normal means.
- Regime: 2 states on the asinh distance from each hour's 28-day median, own level and variance per state, a
  shared hour shape, fixed switching chances; EM with a variance floor.
- Regime TVTP: switching chances moved by demand and the day before's level (Diebold, Lee and Weinbach, 1994).
- Regime 3: three states (calm, elevated, spike).
- LEAR + regime: LEAR for the level, two states on LEAR's errors for the offset and the spread.
- Combination: mean of LEAR, regime 3 and 7-day mean, quantiles averaged.

Every model except two-part gives 5%-95% quantiles (normal mixtures in asinh for LEAR and the regime models; the
last 28 days' errors for the naive ones).

## 4. Evaluation

RMSE and CRPS (2 x mean pinball over 19 quantiles), on hours where every model has a forecast. Pooled
Diebold-Mariano: each series' daily loss divided by "yesterday"'s mean loss, averaged over series per day, Newey-West
with 7 lags. Holm within each question. Model confidence set (Hansen et al., 2011) per product group at 10%.
Coverage of the 50% and 90% bands. All tests are reproduced in R (forecast::dm.test, MCS::MCSprocedure, sandwich::NeweyWest,
lmtest::coeftest) from the same inputs: r/check.R, output in results/test/r/r_output.txt.

Battery: 1 MW / 2 MWh, 90% round trip, endurance FCR-N 1 h, FCR-D 20 min, aFRR and mFRR 1 h, DK1 FCR 30 min. At
07:15 on D-1 the battery chooses reserve MW per hour from the forecast, then trades day-ahead on D's real prices.
Price taker, pay-as-cleared, no activation energy: euros are upper bounds, the ranking of forecasts is the result.

Batteries and prices: daily log price per product (areas averaged) on day-ahead level and spread, weekday, month,
market rule steps and log battery MW; fit to 30 Apr 2026; does the battery term forecast the test window better?

## 5. Results (test window, 1 May to 25 Nov 2026, 209 days)

One series broke the pooled scaling: aFRR down DK1 fell to about 0.02 EUR/MW per hour and 81% of its hours equal
the day before, so "yesterday"'s loss is near 0 and every other model's ratio explodes (10-25). We report the locked
pooled tests and the same tests without that series (RULES.md, dated section); the per-series tests agree with the
second.

Point and probabilistic accuracy (pooled, without aFRR down DK1; locked version in brackets):
- Q1: LEAR beats yesterday: MSE 0.65 of yesterday's, CRPS 0.80, both p < 0.001 [locked: 1.06 and 1.24, driven by
  the one series]. Per series LEAR is lower on 28 of 29 (MSE) and 29 of 29 (CRPS), significantly so on 21 and 24
  after Holm, never significantly worse.
- Q2: no regime model beats LEAR. Regime 3: CRPS +6%, MSE +16%. LEAR + regime: CRPS +1%, MSE +2% (p for "better"
  > 0.99). Per series, regime 3 is significantly worse than LEAR on 6-8 series and better on 0-1.
- Q3: the exploration finding for mFRR did not hold: regime 3 CRPS 1.33 x LEAR's on the two mFRR series.
- Q4: outside inputs add nothing: LEAR-X CRPS +1%, MSE +1%.
- Q5: the combination beats LEAR: CRPS -3% and MSE -3% (p < 0.001 and 0.008); significantly better on 10 of 29
  series (CRPS), worse on 1. For aFRR it is the only model left in the 10% model confidence set.
- Calibration: the combination's 90% band holds 89-96% of real prices; LEAR's 83-92%; LEAR + regime's 81-91%.

Battery money (Q6): LEAR earns 2.6% more than yesterday over the five areas (p < 0.001). Per MW-year (summer and
autumn only, so lower than a full year): DK1 239k vs 225k, DK2 242k vs 238k, NO2 161k vs 160k, SE3 211k vs 205k,
SE4 261k vs 256k EUR; perfect foresight 284k, 309k, 174k, 256k, 318k. LEAR gets 78-92% of perfect foresight; the
regime models 74-92%. Day-ahead only: 26-39%, so reserves are most of the money. The model barely matters in NO2
(aFRR only); it matters most in DK1 (+14k EUR per MW-year over yesterday and over the best regime model, +25k over regime 3).

Batteries and prices (Q7): fitted to 30 Apr 2026, adding log Swedish battery MW makes the test forecasts better for
FCR-N (RMSE 0.564 vs 0.594, p < 0.001), FCR-D up (1.104 vs 1.144, p < 0.001; May-Aug only, before the static FCR-D
up cap: 1.150 vs 1.212, p < 0.001) and FCR-D down (0.603 vs 0.620, p = 0.016). Fitted battery effects: -0.37 (FCR-N),
-0.55 (FCR-D up), -0.52 (FCR-D down) log points per log MW, so a doubling of battery MW goes with roughly 23-32%
lower prices. For aFRR, mFRR and DK1 FCR the battery term does not help (p > 0.78), as expected: Swedish FCR
batteries are not the marginal supply there.

## 5b. Round 2: every model from the DK1 comparison (same window, not blind)

Eight more candidates, all run, none picked: BMT-X (boosting with multiple testing, Kapetanios et al.), XGBoost-X,
an R network, three PyTorch networks (plain, warm start, Johnson SU distribution) with their DK1 settings frozen,
Chronos-2 (pretrained, no training) and TabPFN v2 (every 7th day, 28 training days: too slow otherwise). Same inputs
as LEAR-X. Point models get their spread from their own last 28 days' errors. Checks, kept out of the tests:
Chronos-2 on prices only, and Timestral (released after the test window, so it may have seen it).

Pooled against LEAR, without aFRR down DK1 (results/round2/questions_drop.csv, reproduced in R):
- Chronos-2 is the only clear win: CRPS 0.90 x LEAR's (p < 0.001 after Holm), lower on 28 of 29 series and
  significantly so on 23. Its mean is worse (MSE 1.59 x), from a few large misses in mFRR.
- BMT-X ties LEAR (CRPS 0.99, p 0.10 after Holm; MSE 1.03). XGBoost-X and TabPFN are 3-12% worse.
- The networks lose clearly (CRPS 1.9-8 x LEAR's, worse on 19-24 series). Not retuned for reserve prices, they give
  a few very large forecasts that dominate their errors. The Johnson SU network's tails reach 1e14 EUR on 0.005% of
  its quantiles.
- R2-Q2: the equal average of all models does not beat the combination, with or without the Johnson SU network
  (CRPS 1.69 x without it). Averaging everything is worse than averaging three sound models.
- Checks: Chronos-2 on prices only already gets CRPS 0.93, so most of the gain is the pretrained model, not the
  inputs. Timestral gets 0.88, but may have seen the window.
- Battery money: Chronos-2 earns 85.2% of perfect foresight against LEAR's 83.9% (pooled p = 0.004). No other
  candidate earns significantly more.

What BMT selects: 2-4 of about 150 inputs per hour. Yesterday's own price dominates, and only 13% of those picks
are the same hour. Demand matters for FCR-D and mFRR, the D-1 day-ahead price for FCR-D down and DK1 FCR, and other
areas' prices only for aFRR.

## 5c. Round 3: offered volumes (FCR only)

No aFRR capacity offers are published in the Nordics. For FCR there are Fingrid's hourly bids, volumes bought and
prices in the Finnish FCR hourly market, and Svenska kraftnat's offered FCR volumes (to 14 Apr 2026, then stopped).
- Forecasting (Finland): LEAR plus the day before's bids, volume bought and log offer ratio beats LEAR a little:
  CRPS 0.990 (p 0.014), MSE 0.988 (p 0.007), from FCR-N and FCR-D up.
- Prices and competition: on the same day, one log point more offers per MW bought goes with 0.6-1.6 log points
  lower prices in Finland and 1.3-1.7 in Sweden (all p < 0.001, Newey-West). Out of sample in Finland it helps
  FCR-N and FCR-D down.
- But the Swedish offer ratio stayed at about 1.5-2 while prices fell tenfold in 2024. The ratio explains daily
  moves, not the fall, which fits batteries bidding lower prices more than offering more MW.

## 6. Discussion

The benchmark is the story, not the regimes. A per-hour lasso on asinh prices already captures what regime models
are meant to capture, and adding a regime layer on its errors changes almost nothing. Regime models forecast the
level of these prices worse, and their extra flexibility does not buy a better distribution once LEAR's spread is
estimated. A plain average of LEAR, the 3-state regime model and the 7-day mean is the best and best calibrated
forecast, in line with the combination literature (Bordignon et al., 2013; Nowotarski and Weron, 2018).

Of the many models in a DK1 day-ahead comparison, only a pretrained time series model (Chronos-2) beats LEAR here,
on distributions and on battery money, with no fitting on these prices at all. The hand-built machine learning
models tie or lose, and networks tuned on day-ahead prices break on reserve prices. Since this is a seen window,
the live test decides whether this holds.

Better forecasts are worth money, but not much: 1-6% of what a battery earns. Most of the value comes from being in
the reserve markets at all. Where a battery sells several reserves (DK1, DK2), the forecast decides the split and
matters more.

The FCR-D price fall lines up with battery entry, and the battery term carries real out-of-sample information for
FCR products only. This is not causal: battery MW grew at the same time as rule changes we control for and others
we may miss, and the MW series has six year-end points.

Limits: round 2 is a backtest on a seen window until the live test is judged; the backtests use D's published
demand as known at 07:15, which for mFRR and FCR-N/D may only be out with the results (the live test uses D-1's); pay-as-cleared and always accepted, no activation energy, one battery size, one test window of 209 days in
summer and autumn, a flat battery series in 2026 (no official point after Q4 2025), and the battery series is
Swedish FCR-D up prequalification for all FCR products.

## References

See paper/literature.md.
