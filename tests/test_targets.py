"""Tests for Stage 2: peak-matching port, death-gap rule, method agreement."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import load_county_data
from src.lags import lagged_pairs
from src.peaks import matched_peaks, pair_case_death_waves, peak_lag
from src.targets import death_reporting_gap, method_agreement

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS = Path(__file__).resolve().parent.parent / "results" / "lag_targets.csv"


@pytest.fixture(scope="module")
def data():
    return load_county_data(DATA_DIR)


@pytest.fixture(scope="module")
def data_as_dashboard():
    """The dashboard does not complete the calendar; port-fidelity checks use the same input."""
    return load_county_data(DATA_DIR, complete_calendar=False)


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
def test_peak_port_matches_dashboard(data_as_dashboard, fips):
    data = data_as_dashboard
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
    # 100,000 people: per-100k equals counts. 50 cases/day; deaths stop after
    # day 60 for 70 days, during which 70 * 50 = 3,500 cases are reported.
    cases = _series([50.0] * 130)
    deaths = _series([1.0] * 60 + [0.0] * 70)
    g = death_reporting_gap(cases, deaths, 100_000, cases.index[0], cases.index[-1])
    assert g["deaths_gap"]
    assert g["longest_zero_death_run"] == 70
    assert g["cases_in_gap"] == pytest.approx(3500)


def test_long_quiet_spell_with_few_cases_is_not_flagged():
    # 90 days without deaths, but only 5 cases/day -> 450 cases (< 500).
    cases = _series([5.0] * 100)
    deaths = _series([1.0] * 10 + [0.0] * 90)
    g = death_reporting_gap(cases, deaths, 100_000, cases.index[0], cases.index[-1])
    assert g["longest_zero_death_run"] == 90
    assert not g["deaths_gap"]


def test_zero_run_shorter_than_60_days_is_not_flagged():
    # 59 zero-death days with 100 cases/day (5,900 cases): too short to count.
    cases = _series([100.0] * 120)
    deaths = _series([1.0] * 61 + [0.0] * 59)
    g = death_reporting_gap(cases, deaths, 100_000, cases.index[0], cases.index[-1])
    assert g["longest_zero_death_run"] == 59
    assert not g["deaths_gap"]


def test_gap_threshold_is_exactly_500_cases_and_60_days():
    # Exactly 60 days and exactly 500 whole cases in the run (20 days of 9 and
    # 40 days of 8). Population 200,000, so per-100k = count / 2.
    run_counts = [9] * 20 + [8] * 40
    cases = _series([c / 2 for c in [9] * 10 + run_counts])
    deaths = _series([1.0] * 10 + [0.0] * 60)
    g = death_reporting_gap(cases, deaths, 200_000, cases.index[0], cases.index[-1])
    assert g["longest_zero_death_run"] == 60
    assert g["deaths_gap"]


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
    for col in ["xcorr_lag", "xcorr_r", "peak_lag", "deaths_gap", "many_corrections",
                "low_correlation", "lag_at_edge", "keep"]:
        assert col in t.columns
    kept = t[t["keep"]]
    assert (kept["xcorr_r"] >= 0.5).all()
    assert not kept["deaths_gap"].any()
    assert ((kept["xcorr_lag"] > 0) & (kept["xcorr_lag"] < 60)).all()
    assert not (kept["state"] == "FL").any()


# ---------------------------------------------------------------- Step B2: lag edges


def test_lag_at_edge_excludes_nonpositive_and_max():
    from src.targets import lag_at_edge
    lags = pd.Series([-14, -1, 0, 1, 30, 59, 60, None], dtype="Int64")
    assert lag_at_edge(lags).tolist() == [True, True, True, False, False, False, True, True]


# ---------------------------------------------------------------- Step B3: split halves

from src.targets import (half_case_date, peak_sharpness, split_half_lags,  # noqa: E402
                         split_half_summary, usable_lag)


def _waves(n_days=500, centers=(120, 330), widths=(20, 30), start="2020-03-01"):
    t = np.arange(n_days)
    v = sum(60 * np.exp(-0.5 * ((t - c) / w) ** 2) for c, w in zip(centers, widths))
    return pd.Series(v + 0.5, index=pd.date_range(start, periods=n_days))


def test_half_case_date_with_constant_cases_is_the_midpoint():
    cases = _series([10.0] * 100)  # 100 days from 2020-06-01
    split = half_case_date(cases, 100_000, cases.index[0], cases.index[-1])
    assert split == cases.index[49]  # day 50 of 100 reaches exactly half


def test_half_case_date_follows_the_cases_not_the_calendar():
    # total 500; after day index 71 the running total is 50 + 22*9 = 248, after
    # index 72 it is 257, so half (250) is first reached at index 72.
    cases = _series([1.0] * 50 + [9.0] * 50)
    split = half_case_date(cases, 100_000, cases.index[0], cases.index[-1])
    assert split == cases.index[72]


def test_split_halves_each_recover_a_known_lag():
    cases = _waves()
    deaths = (cases.shift(14) * 0.02).bfill()
    res = split_half_lags(cases, deaths, 100_000, "2020-05-01", "2021-03-01")
    assert res["lag_h1"] == 14 and res["lag_h2"] == 14
    assert res["usable_h1"] and res["usable_h2"]


def test_usable_lag_rules():
    assert usable_lag(14, 0.8)
    assert not usable_lag(14, 0.49)   # correlation rule
    assert not usable_lag(0, 0.9)     # edge rule
    assert not usable_lag(60, 0.9)
    assert not usable_lag(None, np.nan)


def test_sharp_peak_scores_higher_than_flat_peak():
    narrow = _waves(widths=(5, 6))
    broad = _waves(widths=(60, 70))
    s_narrow = peak_sharpness(narrow, (narrow.shift(14) * 0.02).bfill(), 14,
                              "2020-05-01", "2021-03-01")
    s_broad = peak_sharpness(broad, (broad.shift(14) * 0.02).bfill(), 14,
                             "2020-05-01", "2021-03-01")
    assert s_narrow["sharpness"] > s_broad["sharpness"] > 0


def test_split_half_summary_counts_and_correlation():
    t = pd.DataFrame({
        "lag_h1": [10, 20, 30, 40, 5],
        "lag_h2": [12, 18, 45, 41, 50],
        "usable_both_halves": [True, True, True, True, False],
    })
    s = split_half_summary(t)
    assert s["n_usable_both"] == 4
    assert s["n_within"] == 3
    assert s["share_within"] == pytest.approx(3 / 4)
    assert s["corr"] == pytest.approx(np.corrcoef([10, 20, 30, 40], [12, 18, 45, 41])[0, 1])
    assert "reliability" not in s  # no noise share or R^2 ceiling is claimed


def test_agreement_with_no_usable_counties_is_undefined_not_zero():
    t = pd.DataFrame({"lag_h1": [10], "lag_h2": [12], "usable_both_halves": [False]})
    s = split_half_summary(t)
    assert s["n_usable_both"] == 0
    assert np.isnan(s["share_within"]) and np.isnan(s["corr"])


# ---------------------------------------------------------------- Step E: Florida


def test_florida_counties_are_excluded_and_others_are_not(data):
    """Run the real pipeline on two Florida and two non-Florida counties."""
    from src.data import CountyData
    from src.targets import EXCLUDED_STATES, build_lag_targets
    assert "FL" in EXCLUDED_STATES
    pick = [data.fips("Miami-Dade", "FL"), data.fips("Orange", "FL"),
            data.fips("Maricopa", "AZ"), data.fips("Adams", "PA")]
    sub = CountyData(data.cases_per100k[pick], data.deaths_per100k[pick],
                     data.counties.loc[pick], data.negative_cases[pick],
                     data.negative_deaths[pick])
    t = build_lag_targets(sub)
    assert t.loc[pick[:2], "state_excluded"].all()
    assert not t.loc[pick[:2], "keep"].any()
    assert not t.loc[pick[2:], "state_excluded"].any()
    assert t.loc[pick[2:], "keep"].all()  # both pass every other rule


# ---------------------------------------------------------------- Step F: two waves


def test_wave_lags_recover_known_lag_in_each_wave():
    from src.targets import wave_lags
    # one wave peaking in each window: 2020-08-01 (summer) and 2021-01-01 (winter)
    t0 = pd.Timestamp("2020-03-01")
    peaks = [(pd.Timestamp("2020-08-01") - t0).days, (pd.Timestamp("2021-01-01") - t0).days]
    cases = _waves(n_days=600, centers=peaks, widths=(15, 20))
    deaths = (cases.shift(21) * 0.02).bfill()
    w = wave_lags(cases, deaths)
    assert w["lag_summer"] == 21 and w["lag_winter"] == 21
    assert w["usable_summer"] and w["usable_winter"]


def test_wave_windows_and_death_extension():
    from src.targets import SUMMER_WAVE, WINTER_WAVE
    assert SUMMER_WAVE == ("2020-06-01", "2020-09-30")
    assert WINTER_WAVE == ("2020-10-01", "2021-02-28")
    # deaths for the last winter case day at lag 59 come from 59 days after the window
    cases = _waves(n_days=600)
    deaths = pd.Series(np.arange(600, dtype=float), index=cases.index)
    end = pd.Timestamp(WINTER_WAVE[1])
    _, d = lagged_pairs(cases, deaths, 59, WINTER_WAVE[0], end, window=1)
    assert d[-1] == deaths.loc[end + pd.Timedelta(days=59)]


def test_quality_eligible_ignores_main_period_lag():
    from src.targets import quality_eligible
    t = pd.DataFrame({"deaths_gap": [False, True, False, False],
                      "state_excluded": [False, False, True, False],
                      "low_correlation": [True, False, False, False]})
    assert quality_eligible(t).tolist() == [True, False, False, True]


# ---------------------------------------------------------------- review fixes (A5, A6, B3)


def test_half_case_date_exact_half_with_non_round_population():
    """Exact half reached on day 3 (1+2+2 = 5 of 10 cases). With population
    50,006, per-100k rates summed in floating point fall just below half."""
    pop = 50_006
    counts = [1, 2, 2, 3, 2]
    cases = _series([c / pop * 1e5 for c in counts])
    assert half_case_date(cases, pop, cases.index[0], cases.index[-1]) == cases.index[2]


def test_half_case_date_garland_county_real_fixture(data):
    """Review finding A5: Garland County, AR reaches exactly 5,096 of 10,192 cases
    on 2020-12-23; the floating-point version chose 2020-12-24."""
    f = 5051
    split = half_case_date(data.cases_per100k[f], data.counties.loc[f, "population"])
    assert split == pd.Timestamp("2020-12-23")


@pytest.mark.parametrize("n_cases, flagged", [(499, False), (500, True), (501, True)])
def test_gap_threshold_compares_whole_case_counts(n_cases, flagged):
    """Review finding B3: population 50,006 and exactly 500 cases on one day used to
    give 499.99999999999994 and no flag."""
    pop = 50_006
    idx = pd.date_range("2020-06-01", periods=70)
    cases = pd.Series(0.0, index=idx)
    cases.iloc[30] = n_cases / pop * 1e5
    deaths = pd.Series(0.0, index=idx)
    deaths.iloc[:5] = 1 / pop * 1e5
    g = death_reporting_gap(cases, deaths, pop, idx[0], idx[-1])
    assert g["cases_in_gap"] == n_cases
    assert g["deaths_gap"] is flagged


# ---------------------------------------------------------------- review fix B5


def test_validate_target_table_rejects_frozen_stage2_table(data):
    from src.targets import validate_target_table
    frozen = Path(__file__).resolve().parent.parent / "results" / "lag_targets_stage2_frozen.csv"
    with pytest.raises(ValueError, match="missing columns"):
        validate_target_table(pd.read_csv(frozen), data)


@pytest.mark.skipif(not RESULTS.exists(), reason="results/lag_targets.csv not built yet")
def test_validate_target_table_accepts_current_table_and_catches_tampering(data):
    from src.targets import validate_target_table
    t = pd.read_csv(RESULTS)
    validate_target_table(t, data)
    bad = t.copy()
    fl = bad.index[bad["state"] == "FL"][0]
    bad.loc[fl, ["keep", "state_excluded"]] = [True, False]
    with pytest.raises(ValueError):
        validate_target_table(bad, data)


@pytest.mark.skipif(not RESULTS.exists(), reason="results/lag_targets.csv not built yet")
def test_validate_target_table_rejects_a_dropped_county(data):
    """Review B7: removing one kept county left 989 rows / 676 kept and was accepted."""
    from src.targets import validate_target_table
    t = pd.read_csv(RESULTS)
    with pytest.raises(ValueError, match="1 missing"):
        validate_target_table(t.drop(index=t.index[t["keep"]][0]), data)


@pytest.mark.skipif(not RESULTS.exists(), reason="results/lag_targets.csv not built yet")
def test_validate_target_table_rejects_a_fractional_lag(data):
    """Review B7: a 2.5-day main lag was accepted."""
    from src.targets import validate_target_table
    t = pd.read_csv(RESULTS)
    t["xcorr_lag"] = t["xcorr_lag"].astype(float)
    t.loc[t.index[t["keep"]][1], "xcorr_lag"] = 2.5
    with pytest.raises(ValueError, match="non-integer"):
        validate_target_table(t, data)


# ---------------------------------------------------------------- review B4: custom cap


def test_best_lag_at_a_custom_cap_is_not_usable():
    """A planted 40-day delay searched only up to 30 days lands on the cap (30);
    it must get the same edge treatment as 60 under the default search."""
    from src.targets import wave_lags
    t0 = pd.Timestamp("2020-03-01")
    peaks = [(pd.Timestamp("2020-08-01") - t0).days, (pd.Timestamp("2021-01-01") - t0).days]
    cases = _waves(n_days=600, centers=peaks, widths=(15, 20))
    deaths = (cases.shift(40) * 0.02).bfill()
    w = wave_lags(cases, deaths, max_lag=30)
    assert w["lag_summer"] == 30 and w["lag_winter"] == 30
    assert not w["usable_summer"] and not w["usable_winter"]
    assert usable_lag(29, 0.9, max_lag=30) and not usable_lag(30, 0.9, max_lag=30)


# ---------------------------------------------------------------- review B1: Williamson County


def test_williamson_county_peak_lag_under_calendar_policy(data, data_as_dashboard):
    """Williamson County, IL: with the 14 missing 2023 dates filled (zero new reports)
    the automatic case smoothing is 5 days and two peak pairs fall in the period;
    on the file's own dates it was 14 days and none."""
    from src.peaks import estimate_optimal_smoothing
    f = 17199
    pop = data.counties.loc[f, "population"]
    assert estimate_optimal_smoothing(data.cases_per100k[f].to_numpy()) == 5
    assert peak_lag(data.cases_per100k[f], data.deaths_per100k[f], pop,
                    "2020-06-01", "2021-05-31") == (20.5, 2)
    raw = data_as_dashboard
    assert estimate_optimal_smoothing(raw.cases_per100k[f].to_numpy()) == 14
    lag, n = peak_lag(raw.cases_per100k[f], raw.deaths_per100k[f], pop, "2020-06-01", "2021-05-31")
    assert np.isnan(lag) and n == 0


def test_frozen_notebook_02_never_writes_results():
    """A current-branch run of the frozen notebook must not write into results/."""
    import nbformat
    nb = nbformat.read(Path(__file__).resolve().parent.parent / "notebooks" / "02_lag_targets_all.ipynb", 4)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert ".to_csv(" not in code


# ---------------------------------------------------------------- saved precision


@pytest.mark.skipif(not RESULTS.exists(), reason="results/lag_targets.csv not built yet")
def test_saved_tables_reproduce_threshold_decisions():
    """Correlations are saved at full precision, so recounting each cutoff row of
    results/agreement.csv from results/lag_targets.csv gives the notebook's counts
    (Lycoming County PA has summer r = 0.59996..., which a 4-decimal file rounded to 0.6000)."""
    import re
    t = pd.read_csv(RESULTS)
    agr = pd.read_csv(RESULTS.parent / "agreement.csv")
    q = t[~t["deaths_gap"] & ~t["state_excluded"]]
    fin = q[q["lag_summer"].notna() & q["lag_winter"].notna()]
    ladder = agr[agr["table"].str.startswith("usable-filter ladder")]
    checked = 0
    for _, row in ladder.iterrows():
        m = re.search(r"r >= ([0-9.]+)", row["comparison"])
        if m is None:
            assert len(fin) == row["compared"]
            continue
        cut = float(m.group(1))
        g = fin[(fin["r_summer"] >= cut) & (fin["r_winter"] >= cut)
                & fin["lag_summer"].between(1, 59) & fin["lag_winter"].between(1, 59)]
        assert len(g) == row["compared"], cut
        checked += 1
    assert checked >= 4
    assert t.loc[t["fips"] == 42081, "r_summer"].iloc[0] < 0.6
