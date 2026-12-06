# Is the COVID-19 Case-to-Death Delay Predictable Across U.S. Counties?
How stable is the measured delay between a U.S. county's COVID-19 case curve and its death
curve, and is it predictable from county characteristics? A reliability and data-quality study
using scikit-learn. Extension of my physics senior thesis at Gettysburg College.

Data come from my COVID-19 county dashboard: https://github.com/snyderstack/covid_dashboard

Status: analysis complete through the confirmatory models; write-up pending. See `PLAN.md` for
the question, decisions, and progress, and `HANDOFF.md` for the log of each work session.

## Results

**Question.** For each county with at least 50,000 residents, we estimated the case-to-death lag:
the shift (in days) that best lines up smoothed daily deaths with smoothed daily cases
(cross-correlation, main period June 2020 to May 2021, lags −14 to 60 days). The project began by
asking whether county characteristics predict this lag. It became a study of **whether the lag
is a stable, repeatable measurement**, because the checks below said it largely isn't.

**1. Lags for the same county don't agree across sub-periods or methods.** Final rules: 677
counties kept after quality rules (Florida excluded because its county death reporting stopped
in early June 2021). A county is compared in the half and wave rows only if both of its
sub-period lags are usable (correlation ≥ 0.5, lag 1–59 days). In the peak-matching rows,
counties without a peak-method lag either count as disagreeing or are left out, as labeled.

| Comparison (final rules) | Agree within 7 days / compared | Share | Correlation |
|---|---|---|---|
| Peak matching vs. cross-correlation, all kept counties | 256 / 677 | 37.8% | 0.44 (615 with both) |
| Peak matching vs. cross-correlation, counties with a peak lag | 256 / 615 | 41.6% | 0.44 |
| First half vs. second half of the period (kept counties) | 178 / 518 | 34.4% | 0.17 |
| Summer 2020 wave vs. winter 2020–21 wave (874 quality-eligible counties) | 125 / 358 | 34.9% | 0.13 |

*Historical gate numbers, under earlier rules (kept for the record):* peak-method gate (lags
0–60, older gap rule, Florida included) 187 / 489 kept counties = 38.2% (187 / 436 with a peak
lag = 42.9%); split-half gate (Florida included) 190 / 545 = 34.9%. Each gate needed 50%; the
summer-vs-winter check, with its bar recorded in `PLAN.md` beforehand, also needed 50%.

What this means: **the lag is not stable across sub-periods**, and it agrees only loosely with a
second method applied to the same data (which is a consistency check, not an independent repeat
measurement). This does *not* quantify how much noise is in the full-period lag, and real
changes in the delay over time could contribute to the disagreement.

**2. The measured lag clusters by state.** Among the 677 kept counties, the median lag is 19
days (middle half 12–27). About **44%** of the variance in the measured lag lies between states
(intraclass correlation 0.44, 95% CI 0.25–0.56, resampling whole states). State medians range
from 6 days (Wyoming, 1 county) to 57 days (Delaware, 3 counties); among states with at least 3
kept counties, from 8 (Texas, 41) to 57 (Delaware, 3). Errors shared within a state, such as a
reporting convention, count toward the state share, so this establishes clustering of the
*measured* lag, not of the true delay.

Relation to a simple reporting signal (distinct dates with a negative case or death
correction): across counties ρ = 0.27 (CI 0.10–0.39); within states ρ = 0.00 (CI −0.09–0.09);
across the 49 state means ρ = 0.24 (CI −0.03 to 0.48). The state-level estimate is compatible
with no association as well as a moderate one. Whether state reporting practice drives the
clustering isn't established here.

**3. No model predicted the lag better than the average.** Six county features (share aged 65+,
poverty, log population density, non-federal patient-care primary care physicians per 100k
excluding hospital residents and physicians aged 75+, uninsured rate under 65, hospital beds per
100k; AHRF 2020 values). 5-fold cross-validation grouped by state, so
each model is scored only on states it never saw:

| Model | R² (pooled out of fold) | MAE (days) | Folds with lower MAE than the mean |
|---|---|---|---|
| Predict the training-state mean | −0.03 | 9.9 | reference |
| Linear regression | −0.17 | 10.3 | 3 of 5 |
| Random forest (tuned in nested folds) | −0.08 | 10.1 | 1 of 5 |
| Gradient boosting (tuned in nested folds) | −0.08 | 10.1 | 1 of 5 |

These models test *whether* the lag is predictable in new states, not how well it can be
predicted. No predictability was detected. That isn't evidence that county characteristics are
unrelated to the true delay (see caveats).

**Caveats.**
- *Real change vs. noise.* Summer lags were longer than winter lags on average (25.5 vs. 19.5
  days). Part of the sub-period disagreement may be genuine change in the delay, not
  measurement error.
- *Selection of usable lags.* The sub-period rows use only counties whose lags passed the usable
  rules in both parts, a selected group. Without that filter, 227 of 873 counties with two
  defined wave lags agree within 7 days (26.0%, r = 0.045). Stricter cutoffs raise agreement but
  shrink the group: none of the tested cutoffs from 0.4 through 0.7 reached 50% (44.2% of 120 at
  correlation ≥ 0.7). At 0.85, 12 of only 18 counties agree, which illustrates selection and
  leaves the prespecified gate (r ≥ 0.5) unchanged.
- *Handling of negative corrections.* The main analysis sets downward revisions to zero.
  Taking each revision out of the most recent earlier increases instead changes 67 of the 677
  main-period lags, 22 by more than a week (e.g., Wood County, WV: 21 → 52 days). Neither
  handling is known to be correct.
- *Unequal sub-periods.* Half-period splits fall where half of a county's cases had been
  reported, so first halves range from 122 to 288 days. The summer (122 days) and winter (151
  days) windows differ in length, leave out March–May 2021, and can share raw death data from
  mid-September to early December 2020.
- *Weak power.* There are only 49 states (48 plus DC) in 5 folds, so a small real effect of county
  characteristics would be hard to detect, and the model result is weak evidence that none
  exists.
- *Other explanations for the state pattern.* States also differ in epidemic timing,
  geography, and demographics. Case dates are report dates, and death dates follow different
  conventions by state. None of this has been checked against documented reporting practice.

**Data handling.** Populations for rates and the 50,000-resident cutoff are the USAFacts **2019**
estimates (identical to the AHRF 2019 estimates for all 3,142 counties). The USAFacts files skip
14 dates in 2023. The daily calendar is completed with zero new reports on those dates, which
affects only full-series steps such as the peak method (see `data/README.md`). Results are saved
at full precision.

**Reproducing.** `notebooks/05_reliability_and_reporting.ipynb` (agreement table, sensitivity
checks, state variance, reporting signals) writes `results/lag_targets.csv` and the other
current tables. `notebooks/06_confirmatory_models.ipynb` (models) checks that table against the
eligible counties before using it. `notebooks/02_lag_targets_all.ipynb` is a frozen record of the
two historical gates and must not be run on the current code. To replay it with its original
code and check `results/lag_targets_stage2_frozen.csv` byte for byte, run
`bash scripts/replay_stage2_frozen.sh` (about 3 minutes; needs the full git history). See also
`reviews/independent_review.md` and `HANDOFF.md`.

## Future work
- Compare the state pattern in lags with documented state death-reporting practices (e.g., date
  of death vs. date of report, death-certificate review, backlog releases).

## Layout
- `data/`       input files (USAFacts and AHRF CSVs are committed; vaccination CSV is downloaded separately; see `data/README.md`)
- `notebooks/`  step-by-step exploration, one notebook per stage
- `src/`        reusable code once a notebook step is settled
- `tests/`      checks that the pipeline must pass
- `results/`    saved outputs, each tagged with the commit that produced it
- `prompts/`    the instructions given to each AI agent
- `scripts/`    reproducibility helpers (replay of the frozen Stage 2 notebook)
- `reviews/`    the independent review of the analysis

## How to reproduce
```
git clone https://github.com/snyderstack/covid-death-lag-ml.git
cd covid-death-lag-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/05_reliability_and_reporting.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/06_confirmatory_models.ipynb
```
Run notebook 05 before 06: 05 writes `results/lag_targets.csv`, which 06 reads. The input data
are committed, so no download is needed. Python 3 with the pinned versions in `requirements.txt`.

## License
MIT (see `LICENSE`). The input data belong to their sources (see `data/README.md`).
