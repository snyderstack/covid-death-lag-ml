"""Tests for src/lags.py using synthetic series where the true lag is known."""

import numpy as np
import pandas as pd
import pytest

from src.lags import TIE_TOLERANCE, best_lag, cross_correlation, estimate_lag, lagged_pairs, smooth

SEED = 42
TRUE_LAG = 14


def make_cases(n_days=500, seed=SEED):
    """Three epidemic-like waves of different widths and heights, plus noise.

    Waves of different shapes matter: a perfectly periodic signal would
    correlate equally well at several lags.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    waves = (
        30 * np.exp(-0.5 * ((t - 90) / 15) ** 2)
        + 60 * np.exp(-0.5 * ((t - 250) / 30) ** 2)
        + 20 * np.exp(-0.5 * ((t - 400) / 10) ** 2)
    )
    values = np.clip(waves + rng.normal(0, 1.0, n_days), 0, None)
    index = pd.date_range("2020-03-01", periods=n_days, freq="D")
    return pd.Series(values, index=index)


def shifted_deaths(cases, lag=TRUE_LAG, fatality=0.02):
    """Deaths = a fixed fraction of cases from exactly `lag` days earlier."""
    return (cases.shift(lag) * fatality).fillna(0.0)


def test_exact_14_day_shift_is_recovered():
    cases = make_cases()
    lag, corr = estimate_lag(cases, shifted_deaths(cases))
    assert lag == TRUE_LAG
    assert corr == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("window", [1, 7, 14, 21])
def test_shift_recovered_for_any_smoothing_window(window):
    cases = make_cases()
    lag, _ = estimate_lag(cases, shifted_deaths(cases), window=window)
    assert lag == TRUE_LAG


def test_shift_recovered_inside_a_date_range():
    cases = make_cases()
    lag, _ = estimate_lag(
        cases, shifted_deaths(cases), start="2020-06-01", end="2021-03-31"
    )
    assert lag == TRUE_LAG


def test_shift_recovered_with_noisy_deaths():
    cases = make_cases()
    rng = np.random.default_rng(SEED)
    deaths = shifted_deaths(cases) + rng.normal(0, 0.05, len(cases))
    lag, corr = estimate_lag(cases, deaths)
    assert lag == TRUE_LAG
    assert corr > 0.9


def test_cross_correlation_covers_requested_lags():
    cases = make_cases()
    cc = cross_correlation(cases, shifted_deaths(cases), min_lag=0, max_lag=60)
    assert list(cc.index) == list(range(61))


def test_constant_series_gives_no_lag():
    cases = make_cases()
    flat = pd.Series(0.0, index=cases.index)
    lag, corr = estimate_lag(cases, flat)
    assert lag is None
    assert np.isnan(corr)


def test_centered_smoothing_does_not_move_a_peak():
    index = pd.date_range("2020-01-01", periods=31, freq="D")
    spike = pd.Series(0.0, index=index)
    spike.iloc[15] = 7.0
    s = smooth(spike, 7)
    # The spike is spread evenly over days 12-18, symmetric about day 15.
    assert s.loc[index[12]:index[18]].eq(1.0).all()
    assert s.drop(index[12:19]).fillna(0).eq(0).all()


def test_mismatched_indexes_rejected():
    cases = make_cases()
    with pytest.raises(ValueError):
        estimate_lag(cases, shifted_deaths(cases).iloc[1:])


# ---------------------------------------------------------------- Step A decisions


def test_every_lag_uses_the_same_number_of_days():
    """Deaths are read past `end`, so each lag pairs the same case days."""
    cases = make_cases()
    deaths = shifted_deaths(cases)
    lengths = {
        len(lagged_pairs(cases, deaths, lag, "2020-06-01", "2021-01-31")[0])
        for lag in range(0, 61)
    }
    expected_days = len(pd.date_range("2020-06-01", "2021-01-31"))
    assert lengths == {expected_days}


def test_last_case_day_is_paired_with_death_from_after_end():
    """With end = E and lag L, the last case day E is compared with deaths on E + L,
    which lies after the end date."""
    cases = make_cases()
    deaths = pd.Series(np.arange(len(cases), dtype=float), index=cases.index)
    end = pd.Timestamp("2021-01-31")
    c, d = lagged_pairs(cases, deaths, 30, "2020-06-01", end, window=1)
    assert d[-1] == deaths.loc[end + pd.Timedelta(days=30)]
    assert c[-1] == cases.loc[end]


def test_log1p_transform_recovers_shift():
    cases = make_cases()
    lag, corr = estimate_lag(cases, shifted_deaths(cases), transform="log1p")
    assert lag == TRUE_LAG
    # Not 1.0: log(1 + 0.02x) is not a straight-line function of log(1 + x), so a
    # perfect shift no longer gives a perfect linear correlation after the log.
    assert corr > 0.9


def test_unknown_transform_rejected():
    cases = make_cases()
    with pytest.raises(ValueError):
        estimate_lag(cases, shifted_deaths(cases), transform="sqrt")


# ---------------------------------------------------------------- Step B2: negative lags


def test_negative_lag_is_recovered():
    """Deaths that *lead* cases by 5 days are found at lag -5, not clipped to 0."""
    cases = make_cases()
    deaths = (cases.shift(-5) * 0.02).fillna(0.0)
    lag, corr = estimate_lag(cases, deaths, min_lag=-14, max_lag=60)
    assert lag == -5
    assert corr == pytest.approx(1.0, abs=1e-9)


def test_negative_lag_reads_deaths_before_start():
    cases = make_cases()
    deaths = pd.Series(np.arange(len(cases), dtype=float), index=cases.index)
    start = pd.Timestamp("2020-06-01")
    c, d = lagged_pairs(cases, deaths, -14, start, "2021-01-31", window=1)
    assert d[0] == deaths.loc[start - pd.Timedelta(days=14)]


# ---------------------------------------------------------------- review fix A6: ties


def test_best_lag_picks_earliest_within_tolerance():
    cc = pd.Series([0.50, 0.70, 0.70 + TIE_TOLERANCE / 10, 0.60], index=[3, 4, 5, 6])
    assert best_lag(cc) == 4                      # near-tie: earliest wins
    cc2 = pd.Series([0.50, 0.70, 0.70 + 1e-6, 0.60], index=[3, 4, 5, 6])
    assert best_lag(cc2) == 5                     # real difference: larger wins
    assert best_lag(pd.Series([np.nan, np.nan], index=[0, 1])) is None


@pytest.mark.parametrize("fips, expected", [(6023, 48), (22063, 30)])
@pytest.mark.parametrize("scale", [1.0, 3.7, 0.01])
def test_exact_real_ties_return_earliest_lag_at_any_scale(fips, expected, scale):
    """Review finding A6: Humboldt CA (48 vs 49) and Livingston LA (30 vs 31) have
    exact summer-wave ties (checked with integer arithmetic). The earliest lag must
    win, and a positive rescaling must not change that."""
    from pathlib import Path
    from src.data import load_county_data
    data = load_county_data(Path(__file__).resolve().parent.parent / "data")
    c = data.cases_per100k[fips] * scale
    d = data.deaths_per100k[fips] * scale
    lag, _ = estimate_lag(c, d, "2020-06-01", "2020-09-30", min_lag=-14, max_lag=60)
    assert lag == expected


@pytest.mark.parametrize("window, left, right", [(7, 3, 3), (14, 7, 6), (1, 0, 0)])
def test_smoothing_missing_days_at_each_edge(window, left, right):
    s = smooth(pd.Series(np.ones(40)), window)
    assert int(s.iloc[:20].isna().sum()) == left
    assert int(s.iloc[20:].isna().sum()) == right


# ---------------------------------------------------------------- review B4


@pytest.mark.parametrize("window", [1, 7])
def test_nonzero_constant_series_gives_undefined_correlation(window):
    """Seven identical 0.1 values used to give r = 0 at a defined lag, because the
    computed standard deviation was a tiny positive rounding error."""
    idx = pd.date_range("2020-01-01", periods=30)
    ramp = pd.Series(np.arange(30.0), index=idx)
    flat = pd.Series(0.1, index=idx)
    lag, r = estimate_lag(ramp, flat, min_lag=0, max_lag=0, window=window)
    assert lag is None and np.isnan(r)


def test_non_daily_index_is_rejected():
    """Review B1: a one-row shift must be one calendar day."""
    idx = pd.date_range("2020-01-01", periods=40).delete(20)   # one date missing
    c = pd.Series(np.arange(39.0), index=idx)
    with pytest.raises(ValueError, match="consecutive calendar days"):
        estimate_lag(c, c, min_lag=0, max_lag=5)
