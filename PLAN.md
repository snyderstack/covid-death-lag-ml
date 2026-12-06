# Plan

## Question (revised 2026-12-06)
**The project is now a reliability and data-quality study of the county case-to-death lag.**
How repeatable is a county's cross-correlation lag, how much of its variation sits at the state
level versus the county level, and how strongly is it tied to reporting artifacts? Prediction
from county characteristics is kept only as a confirmatory test of whether the lag is
predictable at all (does any model beat predicting the average?).

Why the question changed (both gates were set before their results were seen):
- **Gate 1, method agreement (failed):** the cross-correlation lag and the dashboard's
  peak-matching lag agreed within 7 days for 38.2% of the 489 kept counties (needed 50%);
  312 of the 489 had a single matched peak pair. Reported as a limitation.
- **Gate 2, split-half reliability (failed):** splitting the main period at each county's
  half-of-cases date, 545 counties had a usable lag in both halves (needed 300: passed), but
  only 34.9% agreed within 7 days (needed 50%). Correlation between half-lags r = 0.17.
  (An earlier version of this line called the Spearman-Brown value 0.30 "an approximate
  ceiling on any model's R^2". That claim is withdrawn, per the independent review in
  reviews/independent_review.md: poor sub-period agreement shows the lag is not stable across
  sub-periods, but it does not quantify noise in the full-period target, and real changes in
  delay over time could contribute.)

## Original question (before 2026-12-06)
Can county characteristics predict the delay between a county's daily case curve and its
daily death curve?

## Target
For each county, the lag (in days) that maximizes the cross-correlation between smoothed daily
cases and smoothed daily deaths, over a fixed period. A second, independent estimate comes from
matching case-wave peaks to death-wave peaks (the method already in the dashboard's
`lag_analysis.py`). The two estimates are compared before any modeling.

## Features (first pass)
Demographic: share aged 65+, poverty rate, population density
Healthcare: primary care physicians per 100k, uninsured rate, hospital beds per 100k
Vaccination: share fully vaccinated (only if the period starts in 2021 or later)

## Decisions made
- [x] Study period: 2020-06-01 to 2021-05-31 (main period). No vaccination features.
- [x] Minimum county size: at least 50,000 residents
- [x] Negative daily corrections stay at zero; counties with more than 10 such days are flagged
- [x] Smoothing: centered 7-day moving average for both cases and deaths; 14-day as a
      sensitivity check
- [x] Lag pairing: deaths extend up to 60 days past the case end date, so every lag uses the
      same number of days
- [x] Lag search -14 to 60 days (was 0-60); drop counties whose best lag is <= 0 or equals 60;
      drop counties whose best correlation is below 0.5; repeat the estimate on log(1+x) as a
      sensitivity check
- [x] Deaths "stop or go flat" (county excluded): 60 or more consecutive days of zero new deaths
      during which the county reported at least 500 cases, within the analysis window
- [x] Florida excluded entirely: county death reporting stopped in early June 2021 (no Florida
      county death after 2021-06-03 in the data), inside the analysis window
- [x] Calendar: dates sorted and the daily calendar completed; a missing date (14 in 2023)
      gets zero new reports, the next reported date carries the increment (data/README.md)
- [x] Population for rates and the 50,000 cutoff: USAFacts file = 2019 estimates
- [x] Cross-validation grouped by state, so no state appears in both training and test folds
- [x] Fixed random seed: 42
- [x] Target: the cross-correlation lag. The Stage 2 gate comparing it with the dashboard's
      peak-matching method failed: only 38.2% of the 489 kept counties agreed within 7 days
      (gate required 50%), and 312 of the 489 had a single matched peak pair in the period.
      This comparison will be reported as a limitation. The peak method is not modified
      further.

## Stages (revised 2026-12-06)
1. Done: lag targets for 5 counties (notebook 01)
2. Done: lags for all counties, exclusions, method comparison, split-half reliability
   (notebook 02)
3. Exclude Florida (county death reporting stopped in early June 2021)
4. Final reliability check: summer 2020 wave vs. winter 2020-21 wave lags, bar set in advance
   (at least 50% of counties within 7 days). No further targets searched, whatever the result.
5. Descriptive: lag distribution by state, state vs. county variance split, relation to
   reporting signals (notebook 05)
6. Confirmatory models: does any model beat the mean? (notebook 06)
7. Write-up

## Original stages
1. Estimate lag targets for 5 counties; plot them; check they look sensible
2. Estimate lags for all counties; compare the two methods; decide which counties to keep
3. Baseline: linear regression vs. predicting the mean, with state-grouped CV
4. Random forest and gradient boosting, same CV
5. Feature importance, checked under different data splits
6. Write-up

## My notes after each stage (in my own words)
Stage 1:
