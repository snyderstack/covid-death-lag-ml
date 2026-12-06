"""Stage 2: lag targets for every eligible county.

For each county with at least ``min_population`` residents this computes
- the cross-correlation lag (main target), 7-day window;
- the same with a 14-day window and with log(1 + x) (sensitivity checks);
- the peak-matching lag from the dashboard method (src/peaks.py);
- data-quality flags: negative corrections, and whether deaths stop or go
  flat during the analysis window.
and decides which counties are kept.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import CountyData, correction_flags
from src.lags import estimate_lag
from src.peaks import peak_lag

# Decisions recorded in PLAN.md
PERIOD_START = "2020-06-01"
PERIOD_END = "2021-05-31"
MIN_POPULATION = 50_000
MIN_LAG, MAX_LAG = -14, 60
MIN_CORRELATION = 0.5
WINDOW = 7
SENSITIVITY_WINDOW = 14
AGREEMENT_DAYS = 7

# TEMPORARY: rule for "deaths stop or go flat" (see death_reporting_gap).
GAP_MIN_DAYS = 21
GAP_CASE_LAG = 14
GAP_MIN_EXPECTED_DEATHS = 5.0


def analysis_window(start=PERIOD_START, end=PERIOD_END, max_lag=MAX_LAG):
    """Death dates used by the lag estimate for case days [start, end]:
    ``start`` to ``end + max_lag``. (Negative lags also read up to 14 days of
    deaths before ``start``; the reporting checks start at ``start``.)"""
    return pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=max_lag)


def death_reporting_gap(cases_per100k: pd.Series, deaths_per100k: pd.Series,
                        population: float, start, end,
                        min_days: int = GAP_MIN_DAYS, case_lag: int = GAP_CASE_LAG,
                        min_expected: float = GAP_MIN_EXPECTED_DEATHS) -> dict:
    """Does a county's death reporting stop or go flat between start and end?

    A "flat stretch" is a run of at least ``min_days`` consecutive days with
    zero new deaths. It is a reporting problem, not just a quiet spell, when
    the county's own case-fatality ratio over [start, end] predicts at least
    ``min_expected`` deaths during the run from the cases reported
    ``case_lag`` days earlier. (With 5 expected and 0 observed, a Poisson
    process gives probability exp(-5), about 0.7%.) A small county with few
    cases is therefore not flagged for having weeks without deaths.

    Returns dict with ``deaths_gap`` (bool), ``longest_zero_death_run``
    (days), and ``max_expected_in_gap`` (expected deaths in the worst run).
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    to_count = population / 100_000
    deaths = deaths_per100k.loc[start:end] * to_count
    cases_all = cases_per100k * to_count
    cases = cases_all.loc[start:end]
    total_cases = cases.sum()
    cfr = deaths.sum() / total_cases if total_cases > 0 else 0.0
    lagged_cases = cases_all.shift(case_lag).loc[start:end].fillna(0).to_numpy()

    zero = (deaths.to_numpy() == 0)
    longest, worst_expected = 0, 0.0
    i, n = 0, len(zero)
    while i < n:
        if zero[i]:
            j = i
            while j < n and zero[j]:
                j += 1
            run = j - i
            longest = max(longest, run)
            if run >= min_days:
                worst_expected = max(worst_expected, cfr * lagged_cases[i:j].sum())
            i = j
        else:
            i += 1
    return {
        "deaths_gap": bool(worst_expected >= min_expected),
        "longest_zero_death_run": int(longest),
        "max_expected_in_gap": float(worst_expected),
    }


def build_lag_targets(data: CountyData, start=PERIOD_START, end=PERIOD_END,
                      min_population: int = MIN_POPULATION) -> pd.DataFrame:
    """One row per county with at least ``min_population`` residents.

    Columns: fips (index), name, state, population, xcorr_lag, xcorr_r,
    xcorr_lag_w14, xcorr_r_w14, xcorr_lag_log, xcorr_r_log, peak_lag,
    peak_pairs, neg_case_days, neg_death_days, many_corrections, deaths_gap,
    longest_zero_death_run, max_expected_in_gap, low_correlation, lag_at_edge,
    keep.
    """
    counties = data.counties[data.counties["population"] >= min_population]
    win_start, win_end = analysis_window(start, end)
    flags = correction_flags(data, win_start, win_end)

    rows = []
    for fips, info in counties.iterrows():
        c = data.cases_per100k[fips]
        d = data.deaths_per100k[fips]
        kw = dict(start=start, end=end, min_lag=MIN_LAG, max_lag=MAX_LAG)
        lag, r = estimate_lag(c, d, window=WINDOW, **kw)
        lag14, r14 = estimate_lag(c, d, window=SENSITIVITY_WINDOW, **kw)
        lag_log, r_log = estimate_lag(c, d, window=WINDOW, transform="log1p", **kw)
        plag, npairs = peak_lag(c, d, info["population"], start, end)
        gap = death_reporting_gap(c, d, info["population"], win_start, win_end)
        rows.append({
            "fips": fips, "name": info["name"], "state": info["state"],
            "population": int(info["population"]),
            "xcorr_lag": lag, "xcorr_r": r,
            "xcorr_lag_w14": lag14, "xcorr_r_w14": r14,
            "xcorr_lag_log": lag_log, "xcorr_r_log": r_log,
            "peak_lag": plag, "peak_pairs": npairs,
            **gap,
        })
    out = pd.DataFrame(rows).set_index("fips").join(flags)
    out["low_correlation"] = ~(out["xcorr_r"] >= MIN_CORRELATION)  # NaN r counts as low
    out["lag_at_edge"] = lag_at_edge(out["xcorr_lag"])
    out["keep"] = ~out["deaths_gap"] & ~out["low_correlation"] & ~out["lag_at_edge"]
    for col in ["xcorr_lag", "xcorr_lag_w14", "xcorr_lag_log"]:
        out[col] = out[col].astype("Int64")
    return out


def lag_at_edge(lags: pd.Series, max_lag: int = MAX_LAG) -> pd.Series:
    """True where the best lag is <= 0 or equals ``max_lag`` (excluded, PLAN.md).

    A best lag of 0 or below means deaths did not trail cases, and a best lag
    at the top of the search range means the true best lag may lie beyond it.
    A missing lag also counts as at the edge.
    """
    lags = lags.astype(float)
    return ~((lags > 0) & (lags < max_lag))


def method_agreement(targets: pd.DataFrame, days: int = AGREEMENT_DAYS) -> dict:
    """Compare cross-correlation and peak-matching lags for kept counties.

    ``share_within`` counts a county without a peak-matched lag as *not*
    agreeing (the strict version used for the gate). ``share_within_matched``
    uses only counties that have both lags.
    """
    kept = targets[targets["keep"]]
    diff = (kept["xcorr_lag"].astype(float) - kept["peak_lag"]).abs()
    has_both = diff.notna()
    return {
        "n_kept": int(len(kept)),
        "n_with_peak_lag": int(has_both.sum()),
        "median_abs_diff": float(diff[has_both].median()) if has_both.any() else np.nan,
        "share_within": float((diff <= days).sum() / len(kept)) if len(kept) else np.nan,
        "share_within_matched": float((diff[has_both] <= days).mean()) if has_both.any() else np.nan,
    }
