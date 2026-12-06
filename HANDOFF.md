# Handoff log

Each agent adds an entry at the end of every session. Newest entry at the bottom.

Template:
## YYYY-MM-DD, <agent/model>, <role>
- What I did:
- Files changed:
- Assumptions I made:
- Open questions for Caden:
- Suggested next step:

## 2026-12-06, Claude Opus 5.5 (Claude Code), builder (infrastructure sprint)
- What I did:
  - Added the starter kit (this file, PLAN.md, prompts/, requirements.txt, folder layout). Kept
    the existing .gitignore and data/README.md unchanged except for appending
    `.ipynb_checkpoints/` to .gitignore. Merged the starter README's status, layout, and setup
    sections into the existing README.
  - Created `.venv` and installed requirements.txt (Python 3.14.5; numpy 2.5.5, pandas 3.1.2,
    scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, pytest 9.2.0).
  - `src/data.py`: loads the USAFacts case, death, and population CSVs, matches on FIPS, and
    returns daily new cases and deaths per 100k (dates × FIPS). Negative daily values are set to
    0 and counted per county (`neg_case_days`, `neg_death_days`). 3,142 counties matched.
  - `src/lags.py`: `smooth`, `cross_correlation`, `estimate_lag`. Date range, smoothing window,
    and lag range are all arguments.
  - `tests/`: 19 pytest tests (see results below).
  - `notebooks/01_lag_targets.ipynb`: runs the functions for the five counties, plots the curves
    and cross-correlation, and has a plain-language markdown cell before every code cell. Run
    with outputs saved.
- Files changed: .gitignore, README.md, HANDOFF.md, PLAN.md, requirements.txt, pytest.ini,
  prompts/*, src/__init__.py, src/data.py, src/lags.py, tests/test_data.py, tests/test_lags.py,
  notebooks/01_lag_targets.ipynb, .gitkeep placeholders.
- Results (full date range 2020-01-22 to 2023-07-23, 7-day window, lags 0–60; NOT a study period):

  | County | FIPS | Best lag (days) | r |
  |---|---|---|---|
  | Adams County, PA | 42001 | 13 | 0.785 |
  | Cook County, IL | 17031 | 16 | 0.558 |
  | Maricopa County, AZ | 4013 | 15 | 0.624 |
  | Miami-Dade County, FL | 12086 | 21 | 0.039 (no real match) |
  | Hennepin County, MN | 27053 | 11 | 0.446 (very flat peak) |

- Test results (`pytest`, 2026-12-06): **19 passed, 0 failed** in 0.42 s.
  - (a) synthetic 14-day shift recovered as exactly 14 days (r = 1.0); also recovered with
    windows 1/7/14/21, inside a date range, and with noisy deaths.
  - (b) FIPS matching: toy tables (shuffled row order, same-named counties in two states, extra
    population row, FIPS 0) and the real files; every county appears exactly once, none lost
    (3,142 = every non-zero FIPS in the case file). Duplicate FIPS raises an error.
  - (c) Adams County PA cases on 2020-12-01: (2047 − 2028) / 103,009 × 100,000 = 18.4450,
    checked by hand against the raw CSV.
- Assumptions I made (each is labeled TEMPORARY in the code):
  1. Negative daily corrections set to 0 (`src/data.py`). Side effect: the daily values add up to
     more than the final cumulative total.
  2. Centered smoothing window (`src/lags.py`), matching the dashboard. It doesn't shift peaks.
  3. At lag L, only days inside [start, end] are paired, so the overlap shrinks by L days.
  4. The notebook uses the full date range because no study period has been chosen.
  - Not TEMPORARY, just stated: FIPS 0 "Statewide Unallocated" rows and zero-population rows
    (Wade Hampton AK 2270, Grand Princess cruise ship 6000) are excluded, since per-100k is
    undefined for them. The first day's daily value equals its cumulative value. Ties in
    correlation go to the shorter lag.
- Open questions for Caden:
  1. **Negative corrections:** keep "set to 0", or spread the correction back over earlier days,
     or drop counties with many corrections? (Max is 129 negative case days in one county.)
  2. **Smoothing:** centered vs. trailing, and is 7 days the right window for deaths too? (The
     dashboard used 21-day smoothing for death peaks.)
  3. **Lag pairing:** should deaths be allowed to run up to 60 days past the end date, so every
     lag uses the same number of days?
  4. **Study period:** the notebook shows this matters most. In this file, Miami-Dade deaths end
     2021-06-03, Maricopa deaths end 2022-04-20, and Cook and Hennepin both stop (2022-12-13,
     2022-06-29). Spring 2020 has high deaths with few cases (limited testing). Which window?
  5. **Correlating levels:** Pearson r on raw smoothed levels is dominated by the largest waves
     and is hurt by the changing death-to-case ratio (Omicron). Is that acceptable, or should
     each wave or year be normalized?
  6. **Small counties:** Adams PA has zero deaths on 71–93% of days per year, so its lag rests on
     a few waves. What minimum county size should apply? (PLAN.md suggests 50,000.)
- Suggested next step: decide the study period and questions 1–3 above, then re-run
  notebook 01 for the same five counties to see whether the peaks sharpen, before starting
  Stage 2. Consider a sensitivity check of how much each best lag moves when the window or
  date range changes slightly. I did not start Stage 2 or fill in your Stage 1 notes in PLAN.md.

## 2026-12-06, Claude Opus 5.5 (Claude Code), builder (Stages 2–4 sprint; stopped at the Stage 2 gate)
- **Outcome: the Stage 2 gate FAILED, so Steps C and D (features, baseline, models) were not
  started.** 489 counties remain (need ≥ 300: pass), but the two lag methods agree within 7 days
  for only 38.2% of them (need ≥ 50%: fail).
- What I did:
  - **Step A:** recorded your six decisions under "Decisions made" in PLAN.md and applied them.
    `src/lags.py` now reads deaths up to 60 days past the case end date (equal-length pairing
    at every lag) and has a `transform="log1p"` option. `src/data.py` keeps the negative-day
    masks, and `correction_flags()` flags counties with more than 10 corrections in a date range.
    TEMPORARY labels for the decided items were removed.
  - **Step B:** ported the dashboard's peak-matching method to `src/peaks.py`. I copied only
    the code path the Time Lag tab uses ("standard" preset, region-based wave detection, peak
    pairing) and credited it in the module docstring. Checked against the dashboard's own
    `analyze_county_lag`, it reproduces the matched peak pairs exactly for 12 counties; four
    are kept as a regression test. `src/targets.py` runs both methods for all 990 counties with
    ≥ 50,000 residents. `notebooks/02_lag_targets_all.ipynb` (run, outputs saved) compares the
    methods, checks the gate, and tests how robust the gate result is.
    `results/lag_targets.csv` has one row per eligible county.
  - Added `!results/*.csv` to .gitignore; otherwise the results file would have been ignored.
  - Nothing new installed; requirements.txt is unchanged.
- Files changed: PLAN.md, HANDOFF.md, .gitignore, src/data.py, src/lags.py, src/peaks.py (new),
  src/targets.py (new), tests/test_data.py, tests/test_lags.py, tests/test_targets.py (new),
  notebooks/02_lag_targets_all.ipynb (new), results/lag_targets.csv (new).
- **Plain-language summary of what was found:**
  - Of 990 counties with ≥ 50,000 residents, 154 have best correlation < 0.5, and 416 are
    flagged because deaths stop or go flat (69 have both). **489 are kept.** Their
    cross-correlation lags have a median of 19 days (IQR 11–27).
  - The cross-correlation lag is **stable within its own method**. Switching from 7- to 14-day
    smoothing moves 95% of counties by ≤ 7 days (median 1 day), and log(1 + x) keeps 80% within
    7 days.
  - It **doesn't agree well with the independent peak-matching method**: median absolute
    difference 9 days, correlation between the two r = 0.46, 38.2% within 7 days (42.9% among
    the 436 counties that have a peak lag).
  - The failure is **not caused by my TEMPORARY choices**. Across eight variants (no gap
    exclusion, three gap thresholds, Florida-only exclusion, two ways of summarizing the peak
    lags), the strict agreement share stays between 35.6% and 39.4%. The only view reaching 50%
    (50.4%) drops peak pairs outside 0–60 days *and* counts only counties with a peak lag.
    That covers 369 of the 489 counties, which isn't a fair reading of the gate.
- **Surprising:**
  - The peak method rests on very little data. 312 of the 489 kept counties have exactly one
    matched peak pair in the period, and 53 have none. Its lags range from −18 to +89 days.
  - 26 kept counties have a cross-correlation lag of exactly 0 days.
  - Lags in the main period are often longer than Stage 1's full-range estimates. Cook IL is
    23 days (16 in Stage 1) and Hennepin MN is 27 days (11 in Stage 1), while the peak method
    gives 33 and 28.
  - My deaths-gap rule is **too aggressive**. Most flagged gaps start in June–August 2020 or
    May–June 2021, when deaths were naturally low (e.g., Eaton County MI: 58 days without
    deaths in summer 2020, about 5 expected). I believe one case-fatality ratio for the whole
    period overstates expected deaths in those lulls, especially after spring-2021 vaccination.
    Florida (40 of 41 counties flagged) is a genuine reporting stop.
- Assumptions I made (labeled TEMPORARY in code):
  1. **Deaths-gap rule** (`src/targets.py`): ≥ 21 consecutive zero-death days with ≥ 5 deaths
     expected from the county's period-average deaths/cases ratio applied to cases 14 days
     earlier, checked over 2020-06-01 to 2021-07-30.
  2. **Peak lag for the period** (`src/peaks.py`): waves are detected on the full series (as
     in the dashboard), a pair counts if its case peak is in the period, and the median lag is
     used when there are two or more pairs. The dashboard's defaults (case smoothing
     auto-selected, death smoothing 21 days, pairs from −21 to +90 days) are kept unchanged.
  3. **log(1 + x)** is applied to the smoothed per-100k rate (`src/lags.py`).
  - Not TEMPORARY, just stated: the correction flag counts negatives over the analysis window
    (2020-06-01 to 2021-07-30) and flags if *either* cases or deaths exceed 10 days (54
    counties). The gate counts a county without a peak lag as not agreeing.
- Not done, because of the gate: Step C (AHRF features, `results/features.csv`, notebook 03,
  baseline), Step D (random forest, gradient boosting, notebook 04), and the two requested
  tests (no state in both training and test folds; one-row-per-county feature table with no
  leakage columns). Those tests need the Stage 3 fold and feature code, which wasn't written.
  I did locate the AHRF columns in advance (2020 vintage, closest to the period):
  `popn_est_ge65_20`, `cens_popn_20`, `pers_povty_pct_20`, `popn_densty_per_squr_mi_20`,
  `phys_nf_prim_care_pc_exc_rsdt_20`, `hosp_beds_20`, and `pers_noins_lt65_pct_20`. AHRF
  has uninsured rates for under-65s only. The dashboard loader has neither overall poverty nor
  uninsured rate.
- Test results (`pytest`, 2026-12-06): **36 passed, 0 failed** (test_data 10, test_lags 15,
  test_targets 11).
- Open questions for Caden:
  1. **What should the gate failure mean?** Options: (a) treat cross-correlation as the
     target anyway, since it's internally stable, and report the disagreement as a limitation;
     (b) improve the second method first (e.g., require ≥ 2 peak pairs, restrict pairs to 0–60
     days, or use 7-day death smoothing for comparability) and re-run the gate; (c) change the
     target or period, e.g., a period with two clear waves per county.
  2. **Is peak matching the right referee?** It's designed to describe waves on the dashboard,
     not to measure a lag precisely, and for most counties it uses one pair of dates.
  3. **Deaths-gap rule:** use a local deaths/cases ratio (e.g., ±60 days around the run)
     instead of one period-wide ratio, raise the expected-deaths threshold, or exclude by state
     reporting practice (e.g., Florida)?
  4. **Lag-0 counties (26):** investigate or exclude?
  5. Notebook 01 still shows Stage 1 results computed with the old pairing over the full date
     range. Re-run it with the new settings, or keep it as a record of Stage 1?
- Suggested next step: decide question 1. If (b), the comparison can be re-run quickly from
  `results/lag_targets.csv` plus `src/peaks.py`, since peak detection takes about two minutes
  for all counties. Stages 3–4 should start only after the gate passes or you change it.
