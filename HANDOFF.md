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
