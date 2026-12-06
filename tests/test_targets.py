"""Tests for Stage 2: peak-matching port, death-gap rule, method agreement."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import load_county_data
from src.peaks import matched_peaks, pair_case_death_waves, peak_lag
from src.targets import death_reporting_gap, method_agreement

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS = Path(__file__).resolve().parent.parent / "results" / "lag_targets.csv"


@pytest.fixture(scope="module")
def data():
    return load_county_data(DATA_DIR)


# ---------------------------------------------------------------- peak-matching port

# Matched (case peak, death peak, lag) pairs produced by the dashboard's own
# lag_analysis.analyze_county_lag (default settings) on the same data files,
# recorded 2026-12-06. The port in src/peaks.py must reproduce them exactly.
DASHBOARD_REFERENCE = {
    42001: [("2020-12-18", "2021-01-06", 19), ("2021-11-12", "2022-01-30", 79)],
    4013: [("2020-07-02", "2020-07-21", 19), ("2020-12-30", "2021-01-07", 8),
           ("2022-01-19", "2022-01-31", 12)],
    17031: [("2020-04-10", "2020-04-21", 11), ("2020-11-12", "2020-12-15", 33),
            ("2022-01-06", "2022-01-22", 16), ("2022-09-07", "2022-09-17", 10)],
    12086: [("2020-04-09", "2020-04-19", 10), ("2020-07-19", "2020-08-08", 20)],
}


@pytest.mark.parametrize("fips", sorted(DASHBOARD_REFERENCE))
def test_peak_port_matches_dashboard(data, fips):
    m = matched_peaks(data.cases_per100k[fips], data.deaths_per100k[fips],
                      data.counties.loc[fips, "population"])
    got = [(str(a.date()), str(b.date()), int(lag)) for a, b, lag in m.values]
    assert got == DASHBOARD_REFERENCE[fips]


def test_peak_lag_uses_pairs_with_case_peak_in_period(data):
    fips = 4013  # Maricopa: case peaks 2020-07-02 (lag 19) and 2020-12-30 (lag 8)
    lag, n = peak_lag(data.cases_per100k[fips], data.deaths_per100k[fips],
                      data.counties.loc[fips, "population"], "2020-06-01", "2021-05-31")
    assert n == 2
    assert lag == pytest.approx(13.5)


def test_pairing_uses_each_death_peak_once():
    case = [{"peak_date": "2020-07-01"}, {"peak_date": "2020-07-10"}]
    death = [{"peak_date": "2020-07-20"}]
    pairs = pair_case_death_waves(case, death)
    assert len(pairs) == 1


# ---------------------------------------------------------------- death-gap rule


def _series(values, start="2020-06-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values)), dtype=float)


def test_deaths_that_stop_while_cases_continue_are_flagged():
    # 100,000 people: per-100k equals counts. 50 cases/day throughout; 1 death
    # per day for 60 days, then deaths stop for 60 days.
    cases = _series([50.0] * 120)
    deaths = _series([1.0] * 60 + [0.0] * 60)
    g = death_reporting_gap(cases, deaths, 100_000, cases.index[0], cases.index[-1])
    assert g["deaths_gap"]
    assert g["longest_zero_death_run"] == 60


def test_quiet_small_county_is_not_flagged():
    # 2 cases/day and a death every ~25 days: weeks with no deaths are expected.
    cases = _series([2.0] * 120)
    d = [0.0] * 120
    for i in (10, 35, 60, 85, 110):
        d[i] = 1.0
    deaths = _series(d)
    g = death_reporting_gap(cases, deaths, 100_000, cases.index[0], cases.index[-1])
    assert not g["deaths_gap"]


def test_short_zero_runs_are_not_flagged():
    # Weekly batch reporting: deaths only every 7th day. No run reaches 21 days.
    cases = _series([50.0] * 120)
    deaths = _series([7.0 if i % 7 == 6 else 0.0 for i in range(120)])
    g = death_reporting_gap(cases, deaths, 100_000, cases.index[0], cases.index[-1])
    assert not g["deaths_gap"]
    assert g["longest_zero_death_run"] == 6


# ---------------------------------------------------------------- method agreement


def test_agreement_counts_missing_peak_lag_as_disagreement():
    t = pd.DataFrame({
        "xcorr_lag": [10, 20, 30, 40],
        "peak_lag": [12.0, 35.0, np.nan, 40.0],
        "keep": [True, True, True, False],
    })
    a = method_agreement(t)
    assert a["n_kept"] == 3
    assert a["n_with_peak_lag"] == 2
    assert a["share_within"] == pytest.approx(1 / 3)
    assert a["share_within_matched"] == pytest.approx(1 / 2)


# ---------------------------------------------------------------- saved results


@pytest.mark.skipif(not RESULTS.exists(), reason="results/lag_targets.csv not built yet")
def test_lag_targets_file_has_one_row_per_eligible_county(data):
    t = pd.read_csv(RESULTS)
    assert t["fips"].is_unique
    eligible = set(data.counties.index[data.counties["population"] >= 50_000])
    assert set(t["fips"]) == eligible
    for col in ["xcorr_lag", "xcorr_r", "peak_lag", "deaths_gap",
                "many_corrections", "low_correlation", "keep"]:
        assert col in t.columns
    kept = t[t["keep"]]
    assert (kept["xcorr_r"] >= 0.5).all()
    assert not kept["deaths_gap"].any()


# ---------------------------------------------------------------- Step B2: lag edges


def test_lag_at_edge_excludes_nonpositive_and_max():
    from src.targets import lag_at_edge
    lags = pd.Series([-14, -1, 0, 1, 30, 59, 60, None], dtype="Int64")
    assert lag_at_edge(lags).tolist() == [True, True, True, False, False, False, True, True]
