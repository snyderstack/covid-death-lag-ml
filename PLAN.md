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
- [ ] Study period: ____ (decide in Stage 1; vaccination features need 2021 or later)
- [ ] Minimum county size: ____ (thesis used 50,000 residents)
- [x] Cross-validation grouped by state, so no state appears in both training and test folds
- [x] Fixed random seed: 42

## Stages
1. Estimate lag targets for 5 counties; plot them; check they look sensible
2. Estimate lags for all counties; compare the two methods; decide which counties to keep
3. Baseline: linear regression vs. predicting the mean, with state-grouped CV
4. Random forest and gradient boosting, same CV
5. Feature importance, checked under different data splits
6. Write-up

## My notes after each stage (in my own words)
Stage 1:
