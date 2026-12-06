# Plan

## Question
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
- [x] Cross-validation grouped by state, so no state appears in both training and test folds
- [x] Fixed random seed: 42
- [x] Target: the cross-correlation lag. The Stage 2 gate comparing it with the dashboard's
      peak-matching method failed: only 38.2% of the 489 kept counties agreed within 7 days
      (gate required 50%), and 312 of the 489 had a single matched peak pair in the period.
      This comparison will be reported as a limitation. The peak method is not modified
      further.

## Stages
1. Estimate lag targets for 5 counties; plot them; check they look sensible
2. Estimate lags for all counties; compare the two methods; decide which counties to keep
3. Baseline: linear regression vs. predicting the mean, with state-grouped CV
4. Random forest and gradient boosting, same CV
5. Feature importance, checked under different data splits
6. Write-up

## My notes after each stage (in my own words)
Stage 1:
