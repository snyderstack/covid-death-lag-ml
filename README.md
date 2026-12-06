# covid-death-lag-ml
How reliably can the delay between a U.S. county's COVID-19 case curve and its death curve be
measured, and is it predictable from county characteristics? A reliability and data-quality
study using scikit-learn. Extension of my physics senior thesis at Gettysburg College.

Data come from my COVID-19 county dashboard: https://github.com/snyderstack/covid_dashboard

Status: analysis complete through the confirmatory models; write-up pending. See `PLAN.md` for
the question, decisions, and progress, and `HANDOFF.md` for the log of each work session.

## Results

**Question.** For each county with at least 50,000 residents, we estimated the case-to-death lag:
the shift (in days) that best lines up smoothed daily deaths with smoothed daily cases
(cross-correlation, main period June 2020 to May 2021). The project began by asking whether
county characteristics predict this lag. It became a study of **whether the lag can be measured
reliably in the first place**, because the checks below said it largely can't.

**1. The county lag is not a repeatable measurement.** Three checks, each with a bar set before
its result was seen (at least 50% of counties agreeing within 7 days):

| Check | Counties compared | Agree within 7 days | Correlation | Reliability* |
|---|---|---|---|---|
| Same period, independent method (dashboard's wave-peak matching) | 489 | 38.2% | 0.46 | n/a |
| Same method, first vs. second half of the period | 545 | 34.9% | 0.17 | 0.30 |
| Same method, summer 2020 wave vs. winter 2020–21 wave | 358 | 34.9% | 0.13 | 0.23 |

\*Spearman–Brown reliability, 2r / (1 + r): roughly the share of the lag's variation across
counties that is repeatable signal rather than noise. It is also an approximate ceiling on the
R² any model can reach. For the peak-matching comparison, counties with no peak-method lag
count as not agreeing, and the correlation uses the 436 counties that had both lags; 312 of
the 489 had only one matched pair of peaks, so that check is weak on both sides.

**2. What repeats is mostly state-level.** Among the 677 counties kept after quality rules
(Florida excluded because its county death reporting stopped in early June 2021), the median
lag is 19 days (middle half: 12–27). About **44%** of the variance in lags lies between states
(intraclass correlation 0.44, 95% CI 0.25–0.56, from resampling whole states). State averages
are partly repeatable across the two halves of the period (r = 0.34), while a county's
deviation from its state's average is not (r = 0.06). State medians range from about 8–10 days
(Texas, New York) to about 37–41 days (Alabama, Virginia). Counties with more reporting
corrections have longer lags across states (Spearman ρ = 0.27, CI 0.10–0.38) but not within a
state (ρ = 0.00). That pattern is consistent with state reporting practice shaping the measured
lag, but this study doesn't establish it.

**3. No model predicted the lag better than the average.** Six county features (share aged
65+, poverty, population density, primary care physicians, uninsured rate, hospital beds),
5-fold cross-validation grouped by state, so each model is scored only on states it never saw:

| Model | R² (out of fold) | MAE (days) |
|---|---|---|
| Predict the training mean | −0.03 | 9.9 |
| Linear regression | −0.17 | 10.3 |
| Random forest (tuned in nested folds) | −0.08 | 10.1 |
| Gradient boosting (tuned in nested folds) | −0.08 | 10.1 |
| *Reliability ceiling* | *about 0.30 (0.23 from waves)* | |

These models test *whether* the lag is predictable, not how well it can be predicted. With
these data and features, no predictability was detected.

**Caveats.**
- *Some disagreement may be real change, not noise.* Summer lags were longer than winter lags
  on average (25.5 vs. 19.5 days). The reliability figures count all disagreement as noise, so
  they may understate how well the lag is measured within a single wave.
- *Selection of usable lags.* Each comparison uses only counties whose lag passed the same
  rules in both parts (correlation ≥ 0.5, lag 1–59 days). That selected subset, and the
  truncated lag range, can shift the agreement and correlation figures in either direction.
- *Weak power.* There are only 49 states (including DC) in 5 folds, and the target's
  reliability is about 0.3. A small real effect of county characteristics would be hard to
  detect, so the null model result is weak evidence that no such effect exists.
- *Shorter windows are noisier.* The halves and waves cover 4–8 months versus 12 for the main
  lag, and they aren't equivalent measurements, so the reliability values are approximate.
- *Other explanations for the state pattern.* States also differ in epidemic timing, geography,
  and demographics. Case dates are report dates, and death dates follow different conventions
  by state. Neither has been checked against documented reporting practice.

Details: `notebooks/02_lag_targets_all.ipynb` (exclusions, both gates),
`notebooks/05_reliability_and_reporting.ipynb` (wave check, state variance, reporting
signals), `notebooks/06_confirmatory_models.ipynb` (models), and `HANDOFF.md`.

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

## Setup
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```
