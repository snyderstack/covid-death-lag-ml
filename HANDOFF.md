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

## 2026-12-06, Claude Opus 5.5 (Claude Code), builder (Step B2/B3; stopped at the split-half gate)
- **Outcome: the split-half reliability gate FAILED, so Steps C and D were not started.**
  545 counties have a usable lag in both halves (need ≥ 300: pass), but only 34.9% agree within
  7 days (need ≥ 50%: fail).
- What I did:
  - PLAN.md: recorded your gate decision (cross-correlation lag stays the target; the peak-method
    gate failed at 38.2%, 312 of 489 counties had a single peak pair, reported as a limitation),
    plus the new lag range, edge rule, and deaths-gap rule. The peak method was not modified.
  - **B2.1:** lags are now searched from −14 to 60 days, and counties with best lag ≤ 0 or = 60
    are excluded (`lag_at_edge`). Tests: a 5-day *lead* is recovered as −5; the edge rule's
    boundaries.
  - **B2.2:** the deaths-gap rule is replaced with "≥ 60 consecutive zero-death days with ≥ 500
    cases on those days", measured within the analysis window (2020-06-01 to 2021-07-30).
    Tests: flagged case, long quiet spell with few cases, 59-day run, exact thresholds.
  - **B3:** `split_half_lags` (split at the half-of-cases date), `usable_lag` (r ≥ 0.5 and
    0 < lag < 60, *fixed before results were seen*), `peak_sharpness` (drop in r at ±7 days),
    and `split_half_summary` (agreement, correlation, Spearman–Brown reliability). Six tests.
  - Rebuilt and re-ran `notebooks/02_lag_targets_all.ipynb`; regenerated
    `results/lag_targets.csv` (990 rows, 33 columns, source commit 6969d63).
  - Nothing new installed; requirements.txt is unchanged.
- Files changed: PLAN.md, HANDOFF.md, src/lags.py, src/targets.py, tests/test_lags.py,
  tests/test_targets.py, notebooks/02_lag_targets_all.ipynb, results/lag_targets.csv.
- **Results:**
  - Exclusions (overlapping): 56 counties with best lag < 0, 27 at 0, 45 at 60; 149 with low
    correlation; 81 with a deaths gap. **710 kept** (median lag 20 days, IQR 12–27).
  - **Former zero-lag counties (26):** 13 now have negative best lags (−13 to −1) and 13 remain
    at 0, so all 26 are excluded by the edge rule (TX 8, NC 5). Looked at by eye:
    - *Collin TX* has a flat correlation plateau from about −5 to +15 days (r ≈ 0.93), so the
      lag is poorly determined.
    - *Cameron TX*'s death wave peaks before a sharp case spike that looks like a reporting
      backlog.
    - *Forsyth NC* has small, noisy deaths and a multi-peaked curve (0.67 at 0, 0.64 near
      15 days).
    - In all three, reporting artifacts or ill-defined curves explain the result, not deaths
      coinciding with cases.
  - **Deaths-gap rule excludes 81 counties in 34 states.** NY 10; FL 6; KY, MO, NC 5 each;
    OH, WI 4 each; AL 3; AK, CA, CO, GA, HI, IL, MN, MS, NM, OR, PA, VA, VT 2 each; KS, MD,
    ME, ND, NE, NJ, RI, SD, TX, UT, WA, WV, WY 1 each. The full list with run lengths and
    case counts is in notebook 02, section 4a, and in the `deaths_gap` column of the CSV.
  - **Split-half:** 637 of the 710 kept counties are usable in half 1 and 614 in half 2;
    **545 in both**. Of those, **34.9% agree within 7 days**. The median difference is 11 days,
    and the correlation between half-lags is **r = 0.17**. Spearman–Brown reliability is
    2r/(1+r) = **0.30**, an approximate ceiling on any model's R². Mean lags are 23.5 vs 24.5
    days, so there's no systematic shift between halves. With the looser rule (r ≥ 0.5 only):
    652 counties, 31.0% agree, r = 0.23.
  - **Sharpness** (kept counties): median 0.055 (IQR 0.037–0.086); 15.5% are below 0.03 (a flat
    top).
- **What the lag data can and cannot support:**
  - *Cannot:* a county-level model of the lag from county characteristics. The county lag is
    mostly measurement noise: about 70% of its variance isn't repeatable across two halves of
    the same period. No subset fixes this. The sharpest-peaked quarter agrees 36.8% of the time
    and the largest-population quarter 42.6%, with half-lag correlations of 0.27 and 0.23.
    Within a state, a county's deviation from the state average isn't repeatable at all
    (r = 0.06), and that within-state variation is what county features would have to explain.
  - *Cannot, as designed:* state-grouped cross-validation on this target. The only somewhat
    repeatable signal is the state average (r = 0.34 across 32 states with ≥ 5 counties). A
    model tested on unseen states would have to predict exactly that state-level component,
    which more plausibly reflects state reporting practice than county health resources.
  - *Can:* descriptive statements. The method is internally consistent on a fixed stretch of
    data (14-day smoothing moves 96.6% of counties by ≤ 7 days, log(1 + x) 79.4%). Typical lags
    over the period cluster around 2–4 weeks (median 20 days). Lag estimates are sensitive to
    reporting artifacts, and this can be documented with examples (edge counties, Florida's
    reporting stop, NY zero-death runs).
  - *Possibly:* a state-level or reporting-practice analysis, or a pooled estimate (e.g., one lag
    per state or region from pooled curves, which averages away county noise). These would need
    a new question in PLAN.md.
- **Surprising:**
  - **Florida slips through the new gap rule.** All 33 kept Florida counties (Miami-Dade
    included) end the window with a 57–59-day zero-death run, because Florida's county death
    reporting stops in early June 2021, 1–3 days short of the 60-day threshold. Their lags use
    death data that are zero for the final two months.
  - New York contributes the most gap exclusions (zero-death runs of 98–210 days with 500–900
    cases), which suggests county death attribution in NY's USAFacts data is unreliable.
  - The half-of-cases split date falls in November 2020–January 2021 for 704 of the 710 kept
    counties. Most splits therefore cut through the winter wave, so each half holds one side of
    the largest wave. This probably lowers split-half agreement. The split rule was set in the
    instructions, so I didn't change it, but it's a caveat on the 0.30 reliability.
- Assumptions I made:
  - TEMPORARY, still open from before: log(1 + x) is applied after smoothing; the peak lag uses
    the median of pairs whose case peak is in the period (not modified, per your instruction).
  - Not TEMPORARY, just stated:
    - A half-lag counts as usable only if it passes the same rules as the main target
      (r ≥ 0.5 and 0 < lag < 60), fixed before results.
    - The gap rule is measured inside the analysis window only.
    - Peak sharpness is computed even when best ± 7 falls outside the search range.
    - Spearman–Brown assumes the two halves are equivalent measurements, which they aren't
      quite, so the 0.30 ceiling is approximate.
- Not done, because of the gate: Steps C and D, `results/features.csv`, notebooks 03 and 04, the
  R² ceiling column in a model results table (the ceiling itself, about 0.30, is reported above
  and in notebook 02, section 8a), and the two fold/feature tests.
- Test results (`pytest`, 2026-12-06): **46 passed, 0 failed** (test_data 10, test_lags 17,
  test_targets 19).
- Open questions for Caden:
  1. **Direction of the project.** With county-level reliability around 0.30, do you want to
     (a) reframe it as a descriptive and data-quality study of lag estimation, with this
     reliability analysis as the main result; (b) move to state- or region-level lags from pooled
     curves; or (c) try a different target (e.g., lag of the single winter wave only, which
     avoids splitting through a wave)?
  2. **Florida:** should the gap rule also catch zero-death runs that touch the end of the
     window (e.g., ≥ 30 days ending at the window's last day)? As written, it misses all of
     Florida by 1–3 days.
  3. **Split rule:** is splitting at the half-of-cases date the test you want, given that it cuts
     the winter wave in two for most counties? An alternative is splitting between waves (e.g.,
     summer 2020 vs. winter 2020–21), which tests whether the lag is stable *across* waves.
  4. **State-level signal:** worth checking whether known state reporting changes (e.g., death-
     certificate dating, backlog dumps) line up with the state-average lags? Virginia (about 42
     days in both halves) and Alabama (about 37) are the clearest candidates.
- Suggested next step: decide question 1. Don't fit models on the county lag as defined. Any
  R² it reached would be capped near 0.3 and would mostly reflect state-level reporting.

## 2026-12-06, Claude Opus 5.5 (Claude Code), builder (Steps E–H: reliability and data-quality study)
- What I did:
  - **PLAN.md:** reframed the project as a reliability and data-quality study, recorded both
    failed gates with their numbers (method agreement 38.2%; split-half 34.9%,
    reliability ≈ 0.30), and added the revised stages and the Florida decision. The original
    question and stages are kept below for history.
  - **Step E:** Florida excluded by name (`EXCLUDED_STATES` in src/targets.py, reason stored).
    Verified in the data: no Florida county records a death after 2021-06-03.
  - **Step F:** `wave_lags` (summer 2020-06-01 to 09-30; winter 2020-10-01 to 2021-02-28;
    deaths read 60 days past each; usable = r ≥ 0.5 and lag 1–59). Before computing, I fixed
    the counties tested as every county with ≥ 50,000 residents passing the data-quality rules
    (no deaths gap, not Florida); main-period kept counties are shown as a secondary set.
  - **Step G:** `src/variance.py`: an ICC from the one-way ANOVA estimator (handles unequal state
    sizes) with cluster-bootstrap CIs that resample whole states (2,000 draws, seed 42). I used
    this instead of a mixed-model package, so nothing was added to requirements.txt.
  - **Step H:** `src/features.py` (six AHRF features, 2020 vintage; columns located via the
    dashboard's ahrf_loader.py, with overall poverty and uninsured added since the loader lacks
    them; density log10-transformed). `src/models.py` (mean, standardized linear, random forest,
    gradient boosting; outer GroupKFold by state, 5 folds, seed 42; inner GroupKFold by state
    for small grids).
  - Notebooks: `05_reliability_and_reporting.ipynb` (E, F, G) and
    `06_confirmatory_models.ipynb` (H), both run with outputs saved and plain-language markdown
    before every code cell. Notebook 02 is now marked as the frozen record of both gates
    (not re-run, so its numbers still match PLAN.md).
  - Results: `results/lag_targets.csv` regenerated (Florida excluded, wave columns),
    `results/variance_split.csv`, `results/reporting_signals.csv`, `results/features.csv`
    (990 counties, identifiers + 6 features only), `results/model_results.csv`.
  - Nothing new installed.
- Files changed: PLAN.md, HANDOFF.md, src/targets.py, src/variance.py (new), src/features.py
  (new), src/models.py (new), tests/test_targets.py, tests/test_variance.py (new),
  tests/test_models.py (new), notebooks/02 (note cell only), notebooks/05 and 06 (new),
  results/*.csv.
- Test results (`pytest`, 2026-12-06): **66 passed, 0 failed** in about 78 s (test_data 10,
  test_lags 17, test_models 10, test_targets 23, test_variance 6). The new tests include:
  no state in both training and test folds (outer folds, inner tuning folds, and the real kept
  counties); the inner search receives the state labels; the feature table has one row per
  eligible county and no target-derived columns; the ICC recovers known variance components.
- **Plain-language summary of the findings:**
  1. **Florida:** removing it takes out 33 counties that passed every other rule (8 more were
     already excluded). **677 counties are kept.**
  2. **The final reliability check failed.** 358 counties had usable lags for both the summer
     and the winter wave, and only **34.9%** agreed within 7 days (bar: 50%). The two wave lags
     correlate at r = 0.13 (Spearman–Brown reliability 0.23). Summer lags are longer on average
     than winter lags (25.5 vs 19.5 days). The main-period kept subset gives the same answer
     (35.6%, r = 0.14). As agreed, no further targets were searched.
  3. **Three independent checks now agree:** a county's lag, as measured here, is not a
     repeatable quantity. It disagrees with another method (38.2%), between halves of the period
     (34.9%), and between waves (34.9%).
  4. **What variation there is, is largely state-level.** Main-period lags have a median of 19
     days (IQR 12–27). The state share of variance is ICC = **0.44 (95% CI 0.25–0.56)**: a state
     SD of about 8 days against a county-within-state SD of about 9 days. Texas and New York have
     state medians around 8–10 days; Virginia and Alabama around 37–41.
  5. **The state-level part lines up with a reporting signal.** Counties with more negative
     corrections have longer lags across states (Spearman ρ = 0.27, CI 0.10–0.38) but not within
     a state (ρ = 0.00, CI −0.09–0.09). Zero-death share shows no clear relation; county size
     shows a weak within-state relation (ρ = 0.10, CI 0.01–0.19).
  6. **No model predicts the lag in unseen states better than the average.** Overall
     out-of-fold R² is −0.03 for the mean, −0.17 for linear, −0.08 for the forest, and −0.08
     for boosting, against a reliability ceiling of about 0.30. Linear regression beats the mean
     in 3 of 5 folds by small margins but loses badly in the Texas/Ohio fold. Forest and
     boosting beat it in 1 fold each.
- **What it means:** the county case-to-death lag from USAFacts data, as estimated by
  cross-correlation, is mostly measurement noise at the county level. Its repeatable part is
  state-level and looks more like a fingerprint of state reporting practice than of local
  demographics or healthcare. A study that uses county lags as an outcome, or treats them as a
  property of the county, would be on weak ground with these data. That's a useful, reportable
  result in its own right: the main finding is about measurement reliability, not about
  COVID-19 biology.
- **What could still be wrong:**
  - *Time variation vs. noise.* The summer–winter difference (25.5 vs 19.5 days) means part of
    the disagreement may be a genuine change in the lag over time (e.g., more testing catching
    cases earlier), not measurement error. The reliability figures treat all disagreement as
    noise, so they may understate how well the lag is measured *within* a wave.
  - *Shorter windows are noisier.* Each half or wave uses 4–8 months of data, versus 12 for the
    main lag. Spearman–Brown corrects for length only if the halves are equivalent
    measurements, which they aren't (different waves, and the split-half rule cut the winter
    wave). The 0.23–0.30 ceilings are approximate.
  - *Selection by the usable rules.* Requiring r ≥ 0.5 and lag 1–59 in each window keeps a
    selected subset (358–545 counties). The edge rule truncates the lag range, which narrows
    the variance and can lower correlations.
  - *State-level confounding.* The ICC and the corrections association are consistent with
    reporting practice, but states also differ in epidemic timing, geography, and demographics.
    I haven't shown that reporting *causes* the state differences. Checking documented state
    reporting changes (death-certificate dating, backlog dumps) against the state medians would
    test it.
  - *Data definitions.* USAFacts cases are by report date, and deaths are by report date in some
    states and date of death in others. That mismatch is my leading explanation for the state
    pattern, but it isn't verified here.
  - *Other reporting breaks.* Florida was excluded by name, but other states may have unflagged
    breaks. New York's long zero-death runs (10 counties excluded) suggest county death
    attribution problems that may also affect kept NY counties.
  - *Models.* The null result has low power. With reliability ≈ 0.3, 49 states, and 5 folds of
    9–10 states each, a small real effect would be hard to detect. Feature choices (2020
    vintage, under-65 uninsured only, log density) and the small tuning grids could matter at
    the margin. A null here is weak evidence of no effect.
  - *Earlier choices still in place:* the peak-method port (checked exactly against the
    dashboard on 12 counties only); log(1 + x) applied after smoothing; the gap-rule thresholds.
    Notebook 01 still shows Stage 1 results under the old settings.
- Open questions for Caden:
  1. Should the write-up treat the state-level pattern as the main positive finding, and if so,
     should I check documented state reporting changes against the state medians (e.g.,
     Virginia, Alabama, Texas, New York)?
  2. Report the summer-vs-winter difference (6 days longer in summer) as a finding, or as a
     caveat on reliability?
  3. Re-run notebook 01 with the final settings, or keep it as the Stage 1 record?
- Suggested next step: the write-up (revised stage 7). Its spine could be the three reliability
  checks, the state variance split, and the confirmatory null, with the limitations above stated
  plainly.

## 2026-12-06, Claude Opus 5.5 (Claude Code), builder (final step: records and README)
- What I did:
  - Added a frozen-record note to the top of `notebooks/01_lag_targets.ipynb` (run at commit
    65319dd with the Stage 1 settings; not re-run), matching the note on notebook 02.
  - Added a **Results** section to README.md. It leads with reliability: a table of the three
    checks (method agreement 38.2% of 489; split-half 34.9% of 545, r = 0.17, reliability 0.30;
    summer vs. winter 34.9% of 358, r = 0.13, reliability 0.23). It then covers the state share
    of variance (ICC 0.44, 95% CI 0.25–0.56) with the corrections association, a model table
    against the ≈ 0.30 ceiling (R²: mean −0.03, linear −0.17, forest −0.08, boosting −0.08),
    and the caveats: the summer–winter shift, selection of usable lags, weak power with 49
    states, shorter windows, and other explanations for the state pattern.
  - Added a **Future work** line: compare the state pattern with documented state
    death-reporting practices.
  - **Revised the README's opening line**, which still said the project predicts lags "from
    demographic, healthcare, and vaccination features." Vaccination features were never used,
    and the results don't support "predicting," so it now describes the reliability question.
    Updated the Status line to "analysis complete through the confirmatory models; write-up
    pending." Please check that the new wording reads as you want it to.
  - Nothing new installed; no files deleted.
- Files changed: notebooks/01_lag_targets.ipynb (note cell only), README.md, HANDOFF.md.
- Test results (`pytest`, 2026-12-06): **66 passed, 0 failed** in about 79 s.
- Open questions for Caden: the three from the previous entry still stand (lead the write-up
  with the state pattern? summer–winter shift as a finding or a caveat? keep notebook 01
  frozen, now marked). Also: should `stage2-4` be merged into main? I haven't opened a PR or
  touched main.
- Suggested next step: review the README Results section, then start the write-up (stage 7 in
  PLAN.md).

## 2026-12-06, Claude Opus 5.5 (Claude Code), builder (review fixes, branch `review-fixes`)
- Source: independent review of `stage2-4` at `1e234d6`, copied to
  `reviews/independent_review.md` (it wasn't in the repo when this session started; Caden
  supplied it from Downloads).
- **Reproduction (before any change).** I reproduced every finding in sections A and B with my
  own scripts:
  - **A1–A9:** all reproduced with the review's numbers. A1: 496 of 518 full-period lags
    differ from the half-average, and Autauga has halves 52/30 and full 51. A2: 187/489,
    187/436, 269/643, 256/614, 190/545, 178/518, 125/358. A3: state-means ρ 0.2288, CI −0.042
    to 0.474; 31 groups r = 0.342, Fisher CI −0.014 to 0.621; deviations r = 0.057. A4: 6–57
    and 8–57. A5: Garland, AR integer split 2020-12-23. A6: exact integer ties for Humboldt
    48/49 and Livingston 30/31. A7: 98 county-days in 67 counties; ρ 0.273350 / 0.002140. A8:
    227/873 = 26.0%, r = 0.045; cutoffs 0.4 → 32.1% (464), 0.7 → 44.2% (120). A9: St. Clair
    288/77 days; Mercer 64.5%; Forsyth 1.009/5.493; Collin 0.913/0.902/0.935; Cameron
    deaths 07-21, cases 08-01.
  - **B2–B9:** reproduced. B2: Harrison 491 vs. 322, and with my own reassignment code 67 of
    677 lags changed, 22 by more than 7 days, Wood WV 21 → 52, Harrison r 0.523 → 0.461. B3:
    the 500-case case is not flagged. B4: constant series gives r = 0 at a defined lag;
    reliability was forced to 0. B5: commit stamps predate the notebooks, and 02 overwrote
    the target. B6: index dropped. B7: by inspection. B8: linear regression lost in 100/100
    shuffled splits. B9: the gate thresholds first appear in the same commit as their
    results.
  - **B1:** reproduced in substance: 14 missing dates in 2023, actual death support
    2020-05-15 to 2021-08-02. My missing-value fixture gave 9, 9, 8 pairs at lags 0, 1, 2
    rather than the review's 7, 8, 8 (different fixture details), but it shows the same
    defect: unequal overlap when a value is missing.
  - **None was unreproducible**, so none was skipped.
- What I changed (one commit per fix; branch `review-fixes`, not merged):
  1. **Reliability claims removed** (README, notebooks 05 and 06, PLAN.md; notebook 02's frozen
     note withdraws them). `pair_agreement` no longer returns a Spearman–Brown "reliability".
     Replacement wording: sub-period lags agree poorly, so the lag is not stable across
     sub-periods; this does not quantify noise in the full-period target, and real changes in
     delay could contribute.
  2. **README:** one agreement table under the final rules with numerators and denominators,
     plus the historical gate numbers labeled as such. The sentence that contradicted the
     peak footnote is gone.
  3. **State-pattern conclusions softened** in notebooks 05 and 06 (their final cells; the
     rebuild moved notebook 05's conclusion from cell 19 to cell 28). Added the 49-state-means
     correlation with a bootstrap CI.
  4. **Split date** uses whole-number cumulative counts. **Tie rule:** correlations within 1e-10
     of the maximum are tied and the earliest lag wins. **Gap threshold** compares whole-number
     cases. Tests: exact-half date at population 50,006, the Garland fixture, a tie helper,
     both real tie fixtures at three scales, and 499/500/501 cases. The old threshold test
     used fractional daily cases and was rewritten with whole numbers.
  5. **State median range** recomputed (6–57; 8–57 for ≥ 3 counties). **Distinct correction
     dates** (`neg_any_days`), with a test.
  6. **Limitations** added: unfiltered agreement (227/873 = 26.0%) with a threshold ladder, and
     correction-handling sensitivity (67/677 lags change, 22 by > 7 days). Both are computed
     in notebook 05 (new helpers `daily_reassigning_corrections`, `load_cumulative`, tested).
  7. **Notebook 02** now writes `results/lag_targets_stage2_frozen.csv` (added, byte-identical
     to its output at `5457076`); its outputs were not re-run. **Notebook 06** runs
     `validate_target_table` (columns, unique FIPS, current keep rule, no excluded state,
     kept-lag ranges) before using the target. Tested against the frozen table and a
     tampered current table.
  8. **requirements.txt pinned** to the tested versions (no installs). Smoothing docstring
     corrected (7/6 NaN days for a 14-day window, with a test). PCP label corrected; the
     review's "excludes ages 75+" is noted as unverified here, since the AHRF dictionary isn't
     in the repo.
- **Every number that changed:**
  - `results/lag_targets.csv`:
    - Garland County, AR (05051): split_date 2020-12-24 → 2020-12-23, r_h1 0.7209 → 0.7211,
      r_h2 0.8612 → 0.8593 (lags still 24 and 6).
    - Humboldt, CA (06023) lag_summer 49 → 48; Livingston, LA (22063) 31 → 30.
    - New column neg_any_days.
    - No keep, usable, gap, or main-period lag value changed. 677 kept, 81 gap flags.
  - **Wave agreement:** r 0.129003 → 0.129123 (primary); 0.136053 → 0.136182 (kept cohort).
    Agreement unchanged at 125/358 and 119/334.
  - **Correction signal** (distinct dates instead of summed counts): across counties ρ
    0.268245 → 0.273350 (CI upper 0.38 → 0.39); within states 0.003306 → 0.002140.
    **New:** state-means ρ 0.236 (CI −0.03 to 0.48) on 49 states. (The review's 0.2288 used
    the summed counts; reproduced exactly with those.)
  - **README numbers:**
    - State median range "8–10 to 37–41" → "6–57 (8–57 for ≥ 3 counties)".
    - Agreement table now under the final rules: split halves 178/518 = 34.4% (was the
      historical 34.9% of 545) and peak matching 256/677 = 37.8% and 256/614 = 41.7% (was the
      historical 38.2% of 489). Historical gates are listed separately.
    - Removed: reliability 0.30/0.23, "≈ 70% noise", and the R² ceiling row.
    - Added: 26.0% unfiltered agreement, 67/22 correction sensitivity, 122–288-day halves.
  - **Model results:** unchanged (metrics and features identical). The ceiling columns were
    removed from `results/model_results.csv`.
  - **New results files:** `results/agreement.csv`, `results/lag_targets_stage2_frozen.csv`.
- Test results (`pytest`, 2026-12-06): **87 passed, 0 failed** in about 80 s (test_data 13,
  test_lags 27, test_models 10, test_targets 31, test_variance 6).
- **Reproduced but not fixed** (outside the eight requested fixes; open for Caden):
  - **B1:** dates aren't checked for continuity, and lag shifts are by row. The main, split
    and wave windows have complete daily data, so no reported number is affected, but
    full-series uses (the peak method) see the 2023 gaps.
  - **B4:** a constant non-zero series can return r = 0 at a defined lag (floating-point
    standard deviation), and `usable_lag` checks against the default 60 even if a smaller
    maximum lag is searched.
  - **B6:** `run_nested_cv` returns predictions indexed by position, not FIPS.
  - **B7:** several tests check weaker properties than their names suggest.
  - **B8:** the 100-split linear-regression check isn't in notebook 06.
  - **B9:** the repository can't prove when the first two gate thresholds were set.
  - **Section C:** binned plot uses `rank(method="first")`; the 14-day and log sensitivity
    denominators differ from the dual-usable rule; the feature builder doesn't reject zero
    populations or densities; the USAFacts 2019 population vintage (21 counties would cross
    the 50,000 cutoff with 2020 census counts).
- Note on process: two of my commits on this branch initially went in wrong (a test with a
  wrong expected value, and a commit missing its notebook change). Both were corrected by
  amending before anything was pushed.
- Open questions for Caden:
  1. Fix the reproduced-but-unrequested items above (B1, B4, B6, B7, C), or record them as
     known limitations?
  2. Merge `review-fixes` into `stage2-4` (and later main)? Not done, per instructions.

## 2026-12-06, Claude Opus 5.5 (Claude Code), builder (second review pass, branch `review-fixes`)
- Source: Caden's decisions on the remaining review items (B1, B4, B6, B7, section C) plus two
  reproducibility details. I checked each reported problem before fixing it:
  - **B1:** your result reproduced exactly. With the 14 missing 2023 dates filled, 4 kept
    peak estimates change (Weld CO 30 → 29; Williamson IL none → 20.5 from 2 pairs, case
    smoothing 14 → 5 days; Bernalillo NM 39 → 40; Dallas TX 3.5 → 4.5), and the paired
    denominator goes 614 → 615 with 256 agreeing.
  - **B7:** reproduced: a table missing one kept county (989 rows / 676 kept) and a 2.5-day lag
    were both accepted.
  - **Notebook 02:** fails on the current branch in section 8 (`corr_halves`).
  - **Precision:** Lycoming PA r_summer = 0.5999556954 was saved as 0.6000.
  - **Population vintage:** confirmed independently. All 3,142 USAFacts populations equal
    the AHRF 2019 estimate (`f1198419`), the total is 328,239,523, and 11/10 counties would
    cross the cutoff with 2020 census counts.
- What I changed (one commit each):
  1. **B4:** a constant series now gives an undefined correlation (spread below 1e-9 of its
     magnitude), and the usable rule uses the actual search cap, so a best lag at a custom
     cap of 30 is at the edge. Regression tests; the constant test fails on the old code.
  2. **B6:** `run_nested_cv` aligns Series targets and state labels to `X` by FIPS, rejects a
     different county set or a wrong-length array, and returns predictions indexed by FIPS.
     Tested with shuffled, nonconsecutive FIPS and permuted inputs.
  3. **B1, calendar policy:** dates are sorted and the daily calendar completed. A missing
     date gets zero new reports (cumulative carried forward); the next reported date carries
     the increment. The lag functions reject a non-daily index. Documented in
     `data/README.md` and PLAN.md. Tests: synthetic missing and unsorted dates, the 14 real
     filled dates, a non-daily index, and Williamson County (5-day smoothing, 20.5 from 2
     pairs; 14 days and none without filling). The dashboard-fidelity test now loads data
     without calendar completion, as the dashboard does.
  4. **B7:** `validate_target_table(t, data)` requires the table's counties to equal exactly
     the eligible counties derived from freshly loaded data, and whole-number lags in every
     lag column. Tests for both reported failures.
  5. **Section C:** documented the 2019 population vintage (data/README.md, README, PLAN.md)
     and the PCP definition as verified by the review against the AHRF technical dictionary
     (excludes hospital residents and physicians aged 75+). The dictionary isn't in the repo.
     Plot-bin ordering and other minor cleanup deferred, as decided.
  6. **Notebook 02:** `scripts/replay_stage2_frozen.sh` replays it with its original code in
     a temporary git worktree (code at `6969d63`, notebook from `5457076`). It checks the
     output against `results/lag_targets_stage2_frozen.csv` byte for byte and never touches
     the working copy. **Verified: OK** (about 3 minutes; run three times while developing
     the script). Notebook 02's save cell no longer writes anything; its note explains the
     current-branch error and gives the command. Test: the notebook contains no `.to_csv`.
  7. **Precision:** notebooks 05 and 06 save results at full precision. A test recounts every
     cutoff row of `results/agreement.csv` from `results/lag_targets.csv`. Wording: unfiltered
     wave r = 0.045; "none of the tested cutoffs from 0.4 through 0.7 reached 50%"; a 0.85 row
     (12 of 18) is shown as a selection illustration, and the gate is unchanged.
  - Notebooks 05 and 06 re-run; README updated, including a "Reproducing" paragraph.
  - Nothing installed; no files deleted. The temporary replay worktrees were created and
    removed outside the repository by the script.
- **Every number that changed:**
  - **Peak-method lags** (`results/lag_targets.csv`, calendar policy):
    - Weld CO (08123) 30 → 29;
    - Williamson IL (17199) none → 20.5, peak_pairs 0 → 2;
    - Bernalillo NM (35001) 39 → 40;
    - Dallas TX (48113) 3.5 → 4.5;
    - Cuyahoga OH (39035) 74 → none, peak_pairs 1 → 0 (not kept: main lag at the 60-day
      edge).
    - No other column changed for any county. The constant-series fix changed no real value.
  - **Peak agreement (final rules):** paired 256/614 = 41.7% → **256/615 = 41.6%**; all kept
    still 256/677 = 37.8%; correlation 0.4404 → 0.4403 (615 pairs).
  - **Precision:** saved values now carry full precision (e.g., Lycoming r_summer
    0.6000 → 0.5999556953875573), so the 0.6-cutoff count from the saved CSV is 221 (it was
    222 when recounted from the 4-decimal file).
  - **Wording:** unfiltered wave correlation reported as 0.045 (was 0.05). New ladder row: r ≥
    0.85, 12 of 18 (66.7%).
  - **Unchanged:** halves 178/518, waves 125/358 (r 0.129123), unfiltered 227/873, ICC 0.441
    (0.253–0.559), reporting correlations, and all model metrics and features (pooled MAE/R²:
    mean 9.85555/−0.03194, linear 10.33082/−0.17084, forest 10.06261/−0.07528, boosting
    10.09975/−0.07649).
- Test results (`pytest`, 2026-12-06): **100 passed, 0 failed** in about 2 minutes (test_data
  15, test_lags 30, test_models 12, test_targets 37, test_variance 6).
- Still open (deferred by decision): section C plot-bin ordering (`rank(method="first")`), the
  14-day/log sensitivity denominators, and feature-builder checks for zero denominators; the
  100-split experiment is not added. B9 (the timing of the first two gate thresholds can't be
  proven from the repository) remains a stated limit.
- Merge: per Caden's note, `review-fixes` is merged into `stage2-4` after this entry; main is
  untouched.

## 2026-12-06, Claude Opus 5.5 (Claude Code), builder (public release, branch `main`)
- **Pre-flight checks on `review-fixes` (before release):**
  - Clean tree, branch pushed: pass.
  - `pytest`: 100 passed, 0 failed.
  - README has no R² ceiling, noise share, or reporting-practice causal claim: pass.
  - No secrets, API keys, personal paths, or `.venv` tracked: pass. The only "token" hits are
    `LEAKY_TOKENS` in `tests/test_models.py`, a column-name check.
  - Data credits: **failed first.** `data/README.md` named USAFacts and HRSA but had no links.
    Fixed with a "Sources and credit" section (40414fb). Both canonical links load but now
    forward: USAFacts to its COVID-19 overview, HRSA's AHRF page to the Health Workforce
    Explorer.
- **Release changes (fbdf3cf):**
  - README title is now "Is the COVID-19 Case-to-Death Delay Predictable Across U.S. Counties?"
  - MIT `LICENSE`, "Copyright (c) 2026 Caden J. Snyder".
  - A "How to reproduce" section replaces "Setup".
- **Reproduction check:** a fresh clone, run exactly as the README says (new `.venv`,
  `pip install -r requirements.txt`, `pytest`, then nbconvert on notebooks 05 and 06):
  - `pytest`: 100 passed.
  - Run time: about 7 minutes for 05, about 40 seconds for 06.
  - Every `results/` CSV matched the committed one except the `source_commit` tag. The
    exceptions are two random-forest fold MAE values in `model_results.csv` that differ by at
    most 1.8e-15 (floating-point rounding).
  - Nothing from that run was committed.
- **Pull request:** PR #1 (`review-fixes` → `main`) already existed, so it was given a title and
  description; no second PR was opened. It includes the infra and stage2-4 history. Caden
  reviewed and merged it (da55a49).
- **Repository settings (gh):**
  - Description set as given.
  - Website set to https://github.com/snyderstack/covid_dashboard.
  - Topics: machine-learning, scikit-learn, covid-19, epidemiology, time-series,
    cross-correlation, random-forest, gradient-boosting, public-health, python.
  - GitHub detects the MIT license.
- **Visibility:** the repository was already **public** before this session, so no visibility
  change was made. A signed-out request to the repo page returned 200 and showed the README,
  description, topics, and license.
- Nothing installed; no files deleted.
