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
from src.lags import cross_correlation, estimate_lag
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

# PLAN.md: whole states excluded for a known reporting break inside the analysis window.
EXCLUDED_STATES = {
    "FL": ("Florida stopped reporting COVID-19 deaths by county in early June 2021; in the "
           "USAFacts file no Florida county records a death after 2021-06-03, inside the "
           "analysis window (deaths read to 2021-07-30)."),
}

def to_counts(per100k: pd.Series, population: float) -> pd.Series:
    """Per-100k daily values back to whole-number daily counts.

    The rates were made by dividing integer counts by population, so rounding
    recovers the integers exactly; comparisons with thresholds are then made
    on integers, free of floating-point error.
    """
    return (per100k * population / 100_000).round().astype(np.int64)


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
    deaths = deaths_per100k.loc[start:end].to_numpy()
    cases = to_counts(cases_per100k.loc[start:end], population).to_numpy()

    zero = deaths == 0
    longest, most_cases = 0, 0
    i, n = 0, len(zero)
    while i < n:
        if zero[i]:
            j = i
            while j < n and zero[j]:
                j += 1
            longest = max(longest, j - i)
            if j - i >= min_days:
                most_cases = max(most_cases, int(cases[i:j].sum()))
            i = j
        else:
            i += 1
    return {
        "deaths_gap": bool(most_cases >= min_cases),
        "longest_zero_death_run": int(longest),
        "cases_in_gap": most_cases,
    }


def build_lag_targets(data: CountyData, start=PERIOD_START, end=PERIOD_END,
                      min_population: int = MIN_POPULATION) -> pd.DataFrame:
    """One row per county with at least ``min_population`` residents.

    Columns: fips (index), name, state, population, xcorr_lag, xcorr_r,
    xcorr_lag_w14, xcorr_r_w14, xcorr_lag_log, xcorr_r_log, peak_lag,
    peak_pairs, neg_case_days, neg_death_days, many_corrections, deaths_gap,
    longest_zero_death_run, cases_in_gap, low_correlation, lag_at_edge,
    state_excluded, keep.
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
    out["state_excluded"] = out["state"].isin(list(EXCLUDED_STATES))
    out["keep"] = (~out["deaths_gap"] & ~out["low_correlation"] & ~out["lag_at_edge"]
                   & ~out["state_excluded"])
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


# ----------------------------------------------------------- Step B3: split halves


def half_case_date(cases_per100k: pd.Series, population: float,
                   start=PERIOD_START, end=PERIOD_END) -> pd.Timestamp:
    """First date in [start, end] by which at least half of the period's cases
    had been reported.

    Uses whole-number daily counts: the first date where
    2 x (cumulative count) >= (period total). Summing floating-point rates
    instead can fall just short of half on the exact-half day.
    """
    c = to_counts(cases_per100k.loc[start:end], population)
    cum = c.cumsum().to_numpy()
    return c.index[np.argmax(2 * cum >= cum[-1])]


def usable_lag(lag, r, min_r: float = MIN_CORRELATION, max_lag: int = MAX_LAG) -> bool:
    """A lag estimate passes the same rules as the main target:
    correlation >= 0.5 and 0 < lag < ``max_lag`` (60 by default). A best lag
    equal to the search cap is at the edge, whatever the cap is.
    (Fixed before split-half results were seen.)"""
    return lag is not None and not pd.isna(r) and r >= min_r and 0 < lag < max_lag


def split_half_lags(cases_per100k: pd.Series, deaths_per100k: pd.Series,
                    population: float,
                    start=PERIOD_START, end=PERIOD_END, window: int = WINDOW,
                    min_lag: int = MIN_LAG, max_lag: int = MAX_LAG) -> dict:
    """Estimate the lag separately in each half of the period.

    The period is split at the date by which half of the county's cases had
    occurred: half 1 is [start, split], half 2 is [split + 1 day, end]. Each
    half uses the same settings as the main estimate, including reading deaths
    up to ``max_lag`` days past that half's end (so half 1's deaths overlap
    the start of half 2).
    """
    split = half_case_date(cases_per100k, population, start, end)
    h2_start = split + pd.Timedelta(days=1)
    kw = dict(window=window, min_lag=min_lag, max_lag=max_lag)
    lag1, r1 = estimate_lag(cases_per100k, deaths_per100k, start, split, **kw)
    lag2, r2 = estimate_lag(cases_per100k, deaths_per100k, h2_start, end, **kw)
    return {
        "split_date": split.date().isoformat(),
        "lag_h1": lag1, "r_h1": r1, "lag_h2": lag2, "r_h2": r2,
        "usable_h1": usable_lag(lag1, r1, max_lag=max_lag),
        "usable_h2": usable_lag(lag2, r2, max_lag=max_lag),
    }


def peak_sharpness(cases_per100k: pd.Series, deaths_per100k: pd.Series, best_lag,
                   start=PERIOD_START, end=PERIOD_END, window: int = WINDOW,
                   offset: int = 7) -> dict:
    """How sharply peaked the cross-correlation curve is at the best lag.

    ``drop_minus`` = r(best) - r(best - 7) and ``drop_plus`` = r(best) - r(best + 7);
    ``sharpness`` is their mean. Near 0 means a flat top (many lags fit about
    equally well); larger means a well-defined lag. The two neighbours are
    computed even if they fall outside the -14..60 search range.
    """
    if best_lag is None or pd.isna(best_lag):
        return {"drop_minus7": np.nan, "drop_plus7": np.nan, "sharpness": np.nan}
    best_lag = int(best_lag)
    cc = cross_correlation(cases_per100k, deaths_per100k, start, end, window,
                           best_lag - offset, best_lag + offset)
    minus = cc.loc[best_lag] - cc.loc[best_lag - offset]
    plus = cc.loc[best_lag] - cc.loc[best_lag + offset]
    return {"drop_minus7": float(minus), "drop_plus7": float(plus),
            "sharpness": float(np.nanmean([minus, plus]))}


def add_reliability_columns(targets: pd.DataFrame, data: CountyData,
                            start=PERIOD_START, end=PERIOD_END) -> pd.DataFrame:
    """Add peak sharpness (all counties) and split-half lags (kept counties)."""
    out = targets.copy()
    sharp, halves = {}, {}
    for fips in out.index:
        c, d = data.cases_per100k[fips], data.deaths_per100k[fips]
        sharp[fips] = peak_sharpness(c, d, out.loc[fips, "xcorr_lag"], start, end)
        if out.loc[fips, "keep"]:
            halves[fips] = split_half_lags(c, d, out.loc[fips, "population"], start, end)
    out = out.join(pd.DataFrame.from_dict(sharp, orient="index"))
    out = out.join(pd.DataFrame.from_dict(halves, orient="index"))
    for col in ["lag_h1", "lag_h2"]:
        out[col] = out[col].astype("Int64")
    for col in ["usable_h1", "usable_h2"]:
        out[col] = out[col].astype("boolean")
    out["usable_both_halves"] = (out["usable_h1"] & out["usable_h2"]).fillna(False).astype(bool)
    return out


def pair_agreement(targets: pd.DataFrame, col1: str, col2: str, usable_col: str,
                   days: int = AGREEMENT_DAYS) -> dict:
    """Agreement between two lag estimates for the rows where ``usable_col`` is True.

    Returns the number of counties compared (``n_usable_both``), how many agree
    within ``days`` (``n_within``) and that share, the median absolute
    difference, and the Pearson correlation ``corr`` between the two lags
    (NaN if fewer than 3 counties).

    Interpretation: poor agreement between sub-period lags for the same county
    means the lag is not stable across sub-periods. It does not quantify the
    measurement noise in the full-period lag, and real changes in the delay
    over time could contribute to the disagreement.
    """
    both = targets[targets[usable_col].fillna(False).astype(bool)]
    l1, l2 = both[col1].astype(float), both[col2].astype(float)
    within = int(((l1 - l2).abs() <= days).sum())
    return {
        "n_usable_both": int(len(both)),
        "n_within": within,
        "share_within": within / len(both) if len(both) else np.nan,
        "median_abs_diff": float((l1 - l2).abs().median()) if len(both) else np.nan,
        "corr": float(np.corrcoef(l1, l2)[0, 1]) if len(both) > 2 else np.nan,
    }


def split_half_summary(targets: pd.DataFrame, days: int = AGREEMENT_DAYS) -> dict:
    """Agreement between half-period lags among counties usable in both halves."""
    return pair_agreement(targets, "lag_h1", "lag_h2", "usable_both_halves", days)


# ----------------------------------------------------------- Step F: two waves

SUMMER_WAVE = ("2020-06-01", "2020-09-30")
WINTER_WAVE = ("2020-10-01", "2021-02-28")


def wave_lags(cases_per100k: pd.Series, deaths_per100k: pd.Series,
              window: int = WINDOW, min_lag: int = MIN_LAG, max_lag: int = MAX_LAG) -> dict:
    """Lag estimated separately for the summer 2020 and winter 2020-21 waves.

    Same settings as the main estimate: deaths are read up to ``max_lag`` days
    past each window's end, and a wave's lag is usable if r >= 0.5 and
    0 < lag < 60 (``usable_lag``).
    """
    out = {}
    for name, (start, end) in [("summer", SUMMER_WAVE), ("winter", WINTER_WAVE)]:
        lag, r = estimate_lag(cases_per100k, deaths_per100k, start, end,
                              window=window, min_lag=min_lag, max_lag=max_lag)
        out[f"lag_{name}"] = lag
        out[f"r_{name}"] = r
        out[f"usable_{name}"] = usable_lag(lag, r, max_lag=max_lag)
    return out


def quality_eligible(targets: pd.DataFrame) -> pd.Series:
    """Counties passing the data-quality rules (no deaths gap, state not
    excluded), regardless of their main-period lag. Primary set for Step F,
    fixed before the wave results were computed."""
    return ~targets["deaths_gap"] & ~targets["state_excluded"]


def add_wave_columns(targets: pd.DataFrame, data: CountyData) -> pd.DataFrame:
    """Add summer/winter wave lags for every quality-eligible county."""
    out = targets.copy()
    rows = {f: wave_lags(data.cases_per100k[f], data.deaths_per100k[f])
            for f in out.index[quality_eligible(out)]}
    out = out.join(pd.DataFrame.from_dict(rows, orient="index"))
    for col in ["lag_summer", "lag_winter"]:
        out[col] = out[col].astype("Int64")
    for col in ["usable_summer", "usable_winter"]:
        out[col] = out[col].astype("boolean")
    out["usable_both_waves"] = (out["usable_summer"] & out["usable_winter"]).fillna(False).astype(bool)
    return out


def wave_summary(targets: pd.DataFrame, subset: pd.Series | None = None,
                 days: int = AGREEMENT_DAYS) -> dict:
    """Agreement between summer and winter lags (optionally within ``subset``)."""
    t = targets if subset is None else targets[subset]
    return pair_agreement(t, "lag_summer", "lag_winter", "usable_both_waves", days)


# ----------------------------------------------------------- target table check

REQUIRED_TARGET_COLUMNS = [
    "fips", "state", "population", "xcorr_lag", "xcorr_r", "deaths_gap", "low_correlation",
    "lag_at_edge", "state_excluded", "keep", "neg_any_days", "lag_h1", "lag_h2",
    "usable_both_halves", "lag_summer", "lag_winter", "usable_both_waves",
]


def validate_target_table(t: pd.DataFrame, data: CountyData) -> None:
    """Raise ValueError unless ``t`` is a lag table built with the current rules.

    ``data`` is the freshly loaded county data, used to derive the eligible
    counties independently of the table. Checks:
    - the expected columns are present (a table from an older notebook, e.g.
      before the Florida exclusion or the wave columns, fails);
    - FIPS are unique and equal *exactly* the counties with at least
      ``MIN_POPULATION`` residents in ``data`` (no county dropped or added);
    - every lag column holds whole numbers;
    - ``keep`` equals the current keep rule, no kept county is in an excluded
      state, and every kept lag is in 1..MAX_LAG-1 with r >= 0.5.
    """
    df = t.reset_index() if "fips" not in t.columns else t
    missing = [c for c in REQUIRED_TARGET_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"lag table is missing columns {missing}; rebuild it with notebook 05")
    if not df["fips"].is_unique:
        raise ValueError("duplicate FIPS in lag table")
    eligible = set(data.counties.index[data.counties["population"] >= MIN_POPULATION])
    got = set(df["fips"].astype(int))
    if got != eligible:
        raise ValueError(f"lag table counties differ from the eligible counties: "
                         f"{len(eligible - got)} missing, {len(got - eligible)} extra")
    for col in ["xcorr_lag", "lag_h1", "lag_h2", "lag_summer", "lag_winter"]:
        v = pd.to_numeric(df[col], errors="coerce").dropna().astype(float)
        if not (v == np.round(v)).all():
            raise ValueError(f"{col} contains non-integer lags")
    rule = (~df["deaths_gap"].astype(bool) & ~df["low_correlation"].astype(bool)
            & ~df["lag_at_edge"].astype(bool) & ~df["state_excluded"].astype(bool))
    if not (df["keep"].astype(bool) == rule).all():
        raise ValueError("keep column does not match the current keep rule")
    kept = df[df["keep"].astype(bool)]
    if kept["state"].isin(list(EXCLUDED_STATES)).any():
        raise ValueError("a kept county is in an excluded state")
    lag = kept["xcorr_lag"].astype(float)
    if not (((lag > 0) & (lag < MAX_LAG)).all() and (kept["xcorr_r"] >= MIN_CORRELATION).all()):
        raise ValueError("a kept county violates the lag-range or correlation rule")
