"""Estimate a county's case-to-death lag by cross-correlation.

Idea: if deaths follow cases by L days, then the death curve shifted L days
earlier should line up with the case curve. For each candidate lag L we compute
the Pearson correlation between smoothed cases on day t and smoothed deaths on
day t + L. The lag with the highest correlation is the estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def smooth(series: pd.Series, window: int = 7) -> pd.Series:
    """Centered moving average over ``window`` days.

    ``window=1`` returns the series unchanged. The first and last
    ``window // 2`` values are NaN because a full window is not available.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    # TEMPORARY: a *centered* window keeps peaks where they are in time (a
    # trailing window would push both curves about window/2 days later). That
    # matches the dashboard's wave_analysis.smooth_series. An even window cannot
    # be exactly centered; pandas puts the extra day on the left.
    return series.rolling(window, center=True, min_periods=window).mean()


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of two arrays, ignoring positions where either is NaN."""
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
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
) -> pd.Series:
    """Correlation between smoothed cases and smoothed deaths at each lag.

    Parameters
    ----------
    cases, deaths :
        Daily values (e.g. new cases and deaths per 100k) for one county,
        indexed by the same consecutive daily DatetimeIndex.
    start, end :
        Date range to use (inclusive; anything ``pd.Timestamp`` accepts).
        ``None`` means the start or end of the data.
    window :
        Smoothing window in days. Smoothing is done on the full series *before*
        cutting to the date range, so the first and last days of the range
        still get a full window.
    min_lag, max_lag :
        Lags to test, in days. A positive lag means deaths come after cases.

    Returns
    -------
    Series indexed by lag (int days), values are correlations (NaN where the
    correlation is undefined, e.g. a series that is constant in the range).
    """
    if not cases.index.equals(deaths.index):
        raise ValueError("cases and deaths must share the same date index")
    if min_lag < 0 or max_lag < min_lag:
        raise ValueError("need 0 <= min_lag <= max_lag")

    c = smooth(cases.astype(float), window).loc[start:end].to_numpy()
    d = smooth(deaths.astype(float), window).loc[start:end].to_numpy()
    n = len(c)

    # TEMPORARY: both curves are restricted to [start, end], so at lag L only
    # the first n - L case days are paired with the last n - L death days. The
    # number of paired days therefore shrinks slightly as the lag grows. The
    # alternative is to let deaths run up to max_lag days past `end`.
    corr = {}
    for lag in range(min_lag, max_lag + 1):
        corr[lag] = _pearson(c[: n - lag], d[lag:]) if lag < n else np.nan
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
):
    """Best case-to-death lag for one county.

    Takes the same arguments as :func:`cross_correlation`.

    Returns
    -------
    (lag_days, correlation) :
        The lag with the highest correlation, and that correlation. If several
        lags tie, the shortest is returned. If no lag has a defined
        correlation, returns ``(None, nan)``.
    """
    cc = cross_correlation(cases, deaths, start, end, window, min_lag, max_lag)
    if cc.isna().all():
        return None, np.nan
    best = int(cc.idxmax())  # idxmax skips NaN and returns the first maximum
    return best, float(cc.loc[best])
