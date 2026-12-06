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

# PLAN.md: deaths "stop or go flat" = at least GAP_MIN_DAYS consecutive days with
# zero new deaths, during which the county reported at least GAP_MIN_CASES cases.
GAP_MIN_DAYS = 60
GAP_MIN_CASES = 500

def analysis_window(start=PERIOD_START, end=PERIOD_END, max_lag=MAX_LAG):
    """Death dates used by the lag estimate for case days [start, end]:
    ``start`` to ``end + max_lag``. (Negative lags also read up to 14 days of
    deaths before ``start``; the reporting checks start at ``start``.)"""
    return pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=max_lag)


def death_reporting_gap(cases_per100k: pd.Series, deaths_per100k: pd.Series,
                        population: float, start, end,
                        min_days: int = GAP_MIN_DAYS,
                        min_cases: float = GAP_MIN_CASES) -> dict:
    """Does a county's death reporting stop or go flat between start and end?

    Flagged when there is a run of at least ``min_days`` consecutive days with
    zero new deaths, during which the county reported at least ``min_cases``
    new cases (counted on the same days). Runs are measured inside
    [start, end] only.

    Returns dict with ``deaths_gap`` (bool), ``longest_zero_death_run`` (days)
    and ``cases_in_gap`` (cases reported during the qualifying run with the
    most cases; 0 if no run is long enough).
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    to_count = population / 100_000
    deaths = deaths_per100k.loc[start:end].to_numpy()
    cases = (cases_per100k.loc[start:end] * to_count).to_numpy()

    zero = deaths == 0
    longest, most_cases = 0, 0.0
    i, n = 0, len(zero)
    while i < n:
        if zero[i]:
            j = i
            while j < n and zero[j]:
                j += 1
            longest = max(longest, j - i)
            if j - i >= min_days:
                most_cases = max(most_cases, float(cases[i:j].sum()))
            i = j
        else:
            i += 1
    return {
        "deaths_gap": bool(most_cases >= min_cases),
        "longest_zero_death_run": int(longest),
        "cases_in_gap": round(most_cases, 1),
    }


def build_lag_targets(data: CountyData, start=PERIOD_START, end=PERIOD_END,
                      min_population: int = MIN_POPULATION) -> pd.DataFrame:
    """One row per county with at least ``min_population`` residents.

    Columns: fips (index), name, state, population, xcorr_lag, xcorr_r,
    xcorr_lag_w14, xcorr_r_w14, xcorr_lag_log, xcorr_r_log, peak_lag,
    peak_pairs, neg_case_days, neg_death_days, many_corrections, deaths_gap,
    longest_zero_death_run, cases_in_gap, low_correlation, lag_at_edge,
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
