"""Estimate a county's case-to-death lag by cross-correlation.

Idea: if deaths follow cases by L days, then the death curve shifted L days
earlier should line up with the case curve. For each candidate lag L we compute
the Pearson correlation between smoothed cases on day t and smoothed deaths on
day t + L, for every day t in [start, end]. The lag with the highest correlation
is the estimate.

Decisions recorded in PLAN.md:
- centered moving average, 7 days by default (14 days as a sensitivity check);
- deaths are read up to ``max_lag`` days past ``end``, so every lag pairs the
  same set of case days with the same number of death days;
- lags -14 to 60 days (negative = deaths rise before cases, allowed so that a
  best lag of 0 can be told apart from "would have been negative");
  ``transform="log1p"`` repeats the estimate on log(1 + x).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRANSFORMS = (None, "log1p")


def smooth(series: pd.Series, window: int = 7) -> pd.Series:
    """Centered moving average over ``window`` days.

    ``window=1`` returns the series unchanged. Days without a full window are
    NaN: for an odd window, ``window // 2`` days at each end (3 and 3 for 7
    days); for an even window the window cannot be exactly centered, pandas
    puts the extra day on the left, and there are ``window // 2`` NaN days at
    the start and ``window // 2 - 1`` at the end (7 and 6 for 14 days).
    A centered window keeps peaks at the right date (a trailing window would
    push both curves about window/2 days later). Cases and deaths are smoothed
    the same way, so the half-day offset of an even window cancels in the lag.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    return series.rolling(window, center=True, min_periods=window).mean()


def _prepare(series: pd.Series, window: int, transform) -> pd.Series:
    if transform not in TRANSFORMS:
        raise ValueError(f"transform must be one of {TRANSFORMS}")
    out = smooth(series.astype(float), window)
    if transform == "log1p":
        # TEMPORARY: log is applied after smoothing (to the smoothed per-100k
        # rate), so zero-report days don't produce log(1) dips before
        # averaging. See HANDOFF.md open questions.
        out = np.log1p(out)
    return out


def lagged_pairs(
    cases: pd.Series,
    deaths: pd.Series,
    lag: int,
    start=None,
    end=None,
    window: int = 7,
    transform=None,
):
    """The (case, death) value pairs compared at one lag.

    Returns two equal-length numpy arrays: smoothed cases on each day t in
    [start, end] and smoothed deaths on day t + lag. Pairs where either value
    is missing are removed. That happens only when t + lag runs past the end
    of the data, or within ``window // 2`` days of either end of the data.
    """
    if not cases.index.equals(deaths.index):
        raise ValueError("cases and deaths must share the same date index")
    _require_daily(cases.index)
    c = _prepare(cases, window, transform)
    d = _prepare(deaths, window, transform).shift(-lag)  # value on day t is deaths at t + lag
    c = c.loc[start:end].to_numpy()
    d = d.loc[start:end].to_numpy()
    ok = ~(np.isnan(c) | np.isnan(d))
    return c[ok], d[ok]


# A series whose spread is below this fraction of its magnitude is treated as
# constant. Floating-point averaging of identical values can leave a spread of
# ~1e-17 relative, which would otherwise give a meaningless r = 0.
CONSTANT_RTOL = 1e-9


def _is_constant(x: np.ndarray) -> bool:
    spread = float(np.ptp(x))
    return spread <= CONSTANT_RTOL * max(float(np.abs(x).max()), np.finfo(float).tiny)


def _require_daily(index) -> None:
    """Lags are shifts by rows, so a row must be exactly one calendar day."""
    idx = pd.DatetimeIndex(index)
    if len(idx) > 1 and not (idx.to_series().diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("date index must be consecutive calendar days (sorted, no gaps); "
                         "load data with src.data.load_county_data, which completes the calendar")


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r, or NaN if fewer than 3 pairs or either series is constant."""
    if len(x) < 3 or _is_constant(x) or _is_constant(y):
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def cross_correlation(
    cases: pd.Series,
    deaths: pd.Series,
    start=None,
    end=None,
    window: int = 7,
    min_lag: int = 0,
    max_lag: int = 60,
    transform=None,
) -> pd.Series:
    """Correlation between smoothed cases and smoothed deaths at each lag.

    Parameters
    ----------
    cases, deaths :
        Daily values (e.g. new cases and deaths per 100k) for one county,
        indexed by the same consecutive daily DatetimeIndex.
    start, end :
        Range of *case* dates to use (inclusive). ``None`` means the start or
        end of the data. Deaths are taken from [start + lag, end + lag], so
        the data should extend at least ``max_lag`` days past ``end``.
    window :
        Smoothing window in days, applied to the full series before cutting,
        so the first and last days of the range still get a full window.
    min_lag, max_lag :
        Lags to test, in days. A positive lag means deaths come after cases; a
        negative lag means deaths are compared with cases from *later* days.
    transform :
        ``None`` (correlate the smoothed rates) or ``"log1p"`` (correlate
        log(1 + smoothed rate)).

    Returns
    -------
    Series indexed by lag (int days), values are correlations (NaN where the
    correlation is undefined, e.g. a series that is constant in the range).
    """
    if max_lag < min_lag:
        raise ValueError("need min_lag <= max_lag")
    corr = {
        lag: _pearson(*lagged_pairs(cases, deaths, lag, start, end, window, transform))
        for lag in range(min_lag, max_lag + 1)
    }
    out = pd.Series(corr, name="correlation", dtype=float)
    out.index.name = "lag_days"
    return out


def estimate_lag(
    cases: pd.Series,
    deaths: pd.Series,
    start=None,
    end=None,
    window: int = 7,
    min_lag: int = 0,
    max_lag: int = 60,
    transform=None,
):
    """Best case-to-death lag for one county.

    Takes the same arguments as :func:`cross_correlation`.

    Returns
    -------
    (lag_days, correlation) :
        The lag with the highest correlation, and that correlation. Lags whose
        correlation is within ``TIE_TOLERANCE`` of the maximum count as tied,
        and the earliest (smallest) tied lag is returned. If no lag has a
        defined correlation, returns ``(None, nan)``.
    """
    cc = cross_correlation(
        cases, deaths, start, end, window, min_lag, max_lag, transform
    )
    best = best_lag(cc)
    if best is None:
        return None, np.nan
    return best, float(cc.loc[best])


# Correlations closer than this are treated as equal. Exact mathematical ties
# (checked with integer arithmetic on two real counties) differ in floating
# point by far less than this, while genuine differences between lags are far
# larger (the smallest seen in practice are around 1e-6).
TIE_TOLERANCE = 1e-10


def best_lag(cc: pd.Series, tol: float = TIE_TOLERANCE):
    """Earliest lag whose correlation is within ``tol`` of the maximum
    (None if every value is NaN)."""
    if cc.isna().all():
        return None
    top = cc.max()
    tied = cc.index[cc >= top - tol]
    return int(min(tied))
