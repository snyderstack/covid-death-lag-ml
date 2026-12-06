"""Tests for src/data.py: FIPS matching, negative corrections, per-100k values."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import build_county_data, correction_flags, daily_from_cumulative, read_usafacts

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATES = ["2020-03-01", "2020-03-02", "2020-03-03", "2020-03-04"]


def wide(rows):
    """Build a tiny USAFacts-style wide table from (fips, name, state, values)."""
    records = []
    for fips, name, state, values in rows:
        rec = {"countyFIPS": fips, "County Name": name, "State": state, "StateFIPS": 0}
        rec.update(dict(zip(DATES, values)))
        records.append(rec)
    return pd.DataFrame(records)


@pytest.fixture
def toy_tables():
    """Two "Adams County" rows in different states, a statewide-unallocated row,
    deaths listed in a different row order than cases, and a population row for
    a county that is in neither the case nor the death file."""
    cases = wide(
        [
            (0, "Statewide Unallocated", "PA", [0, 1, 2, 3]),
            (17001, "Adams County ", "IL", [0, 10, 30, 60]),
            (42001, "Adams County ", "PA", [5, 5, 25, 20]),
        ]
    )
    deaths = wide(
        [
            (42001, "Adams County ", "PA", [0, 0, 1, 2]),
            (0, "Statewide Unallocated", "PA", [0, 0, 0, 0]),
            (17001, "Adams County ", "IL", [0, 0, 0, 3]),
        ]
    )
    population = pd.DataFrame(
        {
            "countyFIPS": [0, 42001, 17001, 99999],
            "County Name": ["Statewide Unallocated", "Adams County", "Adams County", "Nowhere"],
            "State": ["PA", "PA", "IL", "XX"],
            "population": [0, 200_000, 50_000, 1_000],
        }
    )
    return cases, deaths, population


# ---------------------------------------------------------------- FIPS matching


def test_toy_fips_matching_keeps_each_county_once(toy_tables):
    cd = build_county_data(*toy_tables)
    assert list(cd.counties.index) == [17001, 42001]
    assert list(cd.cases_per100k.columns) == [17001, 42001]
    assert list(cd.deaths_per100k.columns) == [17001, 42001]


def test_toy_fips_matching_aligns_by_code_not_row_order(toy_tables):
    cd = build_county_data(*toy_tables)
    # Adams PA deaths: cumulative 0,0,1,2 -> daily 0,0,1,1; per 100k with pop 200,000
    np.testing.assert_allclose(cd.deaths_per100k[42001], [0, 0, 0.5, 0.5])
    # Adams IL deaths: cumulative 0,0,0,3 -> daily 0,0,0,3; pop 50,000
    np.testing.assert_allclose(cd.deaths_per100k[17001], [0, 0, 0, 6.0])
    assert cd.counties.loc[42001, "state"] == "PA"
    assert cd.counties.loc[17001, "population"] == 50_000


def test_duplicate_fips_is_an_error(toy_tables):
    cases, deaths, population = toy_tables
    cases = pd.concat([cases, cases.iloc[[1]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate FIPS"):
        build_county_data(cases, deaths, population)


@pytest.fixture(scope="module")
def real():
    raw = read_usafacts(DATA_DIR)
    return raw, build_county_data(*raw)


def test_real_fips_matching_never_loses_or_duplicates(real):
    (cases, deaths, population), cd = real
    pop = population.set_index("countyFIPS")["population"]
    expected = {f for f in cases["countyFIPS"] if f != 0 and pop.get(f, 0) > 0}

    for table in (cd.cases_per100k, cd.deaths_per100k):
        assert not table.columns.duplicated().any()
        assert set(table.columns) == expected
    assert not cd.counties.index.duplicated().any()
    assert set(cd.counties.index) == expected
    # Every non-zero FIPS in the case file has a population, so none are lost.
    assert expected == set(cases["countyFIPS"]) - {0}
    assert len(expected) == 3142


def test_real_lookup_distinguishes_same_named_counties(real):
    _, cd = real
    assert cd.fips("Adams County", "PA") == 42001
    assert cd.fips("Adams", "IL") == 17001
    with pytest.raises(KeyError):
        cd.fips("Adams County", "ZZ")


# ---------------------------------------------------------------- daily values


def test_negative_corrections_set_to_zero_and_counted():
    cum = pd.DataFrame(
        {1: [0, 5, 3, 8, 8, 7], 2: [1, 2, 3, 4, 5, 6]},
        index=pd.date_range("2020-03-01", periods=6),
    )
    daily, neg = daily_from_cumulative(cum)
    assert list(daily[1]) == [0, 5, 0, 5, 0, 0]  # -2 and -1 became 0
    assert list(daily[2]) == [1, 1, 1, 1, 1, 1]  # first day = its cumulative value
    assert neg.to_dict() == {1: 2, 2: 0}
    assert (daily >= 0).all().all()


def test_real_series_have_no_negative_values(real):
    _, cd = real
    assert (cd.cases_per100k >= 0).all().all()
    assert (cd.deaths_per100k >= 0).all().all()


# ---------------------------------------------------------------- per 100k by hand


def test_per100k_adams_county_pa_by_hand(real):
    """Adams County PA (FIPS 42001), population 103,009 in the USAFacts file.

    Cumulative cases read straight from covid_confirmed_usafacts.csv:
        2020-11-30: 2028   2020-12-01: 2047   2020-12-02: 2096
    So new cases were 19 on 12-01 and 49 on 12-02, and per 100,000 people:
        19 / 103009 * 100000 = 18.4450...
        49 / 103009 * 100000 = 47.5687...
    """
    (cases, _, population), cd = real
    row = cases.loc[cases["countyFIPS"] == 42001].iloc[0]
    assert (row["2020-11-30"], row["2020-12-01"], row["2020-12-02"]) == (2028, 2047, 2096)
    assert population.set_index("countyFIPS").loc[42001, "population"] == 103009

    s = cd.cases_per100k[42001]
    assert s.loc["2020-12-01"] == pytest.approx(18.4450, abs=1e-4)
    assert s.loc["2020-12-02"] == pytest.approx(47.5687, abs=1e-4)


def test_correction_flags_count_inside_date_range_and_flag_above_10(toy_tables):
    cases, deaths, population = toy_tables
    cd = build_county_data(cases, deaths, population)
    # Adams PA cases: cumulative 5,5,25,20 -> one negative day on 2020-03-04.
    flags = correction_flags(cd)
    assert flags.loc[42001, "neg_case_days"] == 1
    assert flags.loc[17001, "neg_case_days"] == 0
    assert not flags["many_corrections"].any()
    # Outside the range, the correction is not counted.
    assert correction_flags(cd, end="2020-03-03").loc[42001, "neg_case_days"] == 0
    # With a threshold of 0, one correction is enough to be flagged.
    assert correction_flags(cd, max_days=0).loc[42001, "many_corrections"]


def test_flag_threshold_is_more_than_10_days():
    index = pd.date_range("2020-03-01", periods=40)
    # 11 drops in a county -> flagged; 10 drops -> not flagged
    def cum_with_drops(n):
        vals, total = [], 100
        for i in range(40):
            total += -1 if i % 3 == 1 and i // 3 < n else 2
            vals.append(total)
        return vals
    rows = [(1001, "A", "AL", cum_with_drops(11)), (1003, "B", "AL", cum_with_drops(10))]
    recs = []
    for fips, name, state, vals in rows:
        rec = {"countyFIPS": fips, "County Name": name, "State": state, "StateFIPS": 1}
        rec.update({d.strftime("%Y-%m-%d"): v for d, v in zip(index, vals)})
        recs.append(rec)
    wide_cum = pd.DataFrame(recs)
    pop = pd.DataFrame({"countyFIPS": [1001, 1003], "County Name": ["A", "B"],
                        "State": ["AL", "AL"], "population": [60_000, 60_000]})
    cd = build_county_data(wide_cum, wide_cum, pop)
    flags = correction_flags(cd)
    assert flags.loc[1001, "neg_case_days"] == 11 and flags.loc[1001, "many_corrections"]
    assert flags.loc[1003, "neg_case_days"] == 10 and not flags.loc[1003, "many_corrections"]


def test_neg_any_days_counts_distinct_dates_once():
    """Review finding A7: a date with both a case and a death correction is one
    correction date, not two."""
    index = pd.date_range("2020-03-01", periods=5)
    def wide_cum(vals):
        rec = {"countyFIPS": 1001, "County Name": "A", "State": "AL", "StateFIPS": 1}
        rec.update({d.strftime("%Y-%m-%d"): v for d, v in zip(index, vals)})
        return pd.DataFrame([rec])
    cases = wide_cum([10, 12, 11, 15, 14])   # negative on days 3 and 5
    deaths = wide_cum([1, 2, 1, 3, 3])       # negative on day 3 only
    pop = pd.DataFrame({"countyFIPS": [1001], "County Name": ["A"], "State": ["AL"],
                        "population": [60_000]})
    flags = correction_flags(build_county_data(cases, deaths, pop))
    row = flags.loc[1001]
    assert (row["neg_case_days"], row["neg_death_days"], row["neg_any_days"]) == (2, 1, 2)


def test_reassigning_corrections_sums_to_net_change():
    """Review finding B2: clipping keeps the over-count; reassignment removes it
    from the most recent earlier increments."""
    from src.data import daily_reassigning_corrections
    cum = [0, 10, 30, 50, 20, 25]          # downward revision of 30 on day 5
    clipped, _ = daily_from_cumulative(pd.DataFrame({1: cum}))
    assert clipped[1].sum() == 55          # over-counts the net change (25)
    inc = daily_reassigning_corrections(cum)
    assert inc.sum() == 25
    assert (inc >= 0).all()
    assert list(inc) == [0, 10, 10, 0, 0, 5]  # 30 removed: 20 from day 4, then 10 from day 3


def test_load_cumulative_matches_clipped_daily_where_no_corrections():
    from src.data import load_cumulative
    cum_c, _ = load_cumulative(DATA_DIR)
    _, cd = None, build_county_data(*read_usafacts(DATA_DIR))
    f = 42001  # Adams PA: 2028 -> 2047 on 2020-12-01
    assert cum_c.loc["2020-12-01", f] - cum_c.loc["2020-11-30", f] == 19


# ---------------------------------------------------------------- review B1: calendar policy


def test_missing_date_gets_zero_new_reports_and_dates_are_sorted():
    # columns deliberately out of order, 2020-03-03 missing
    rec = {"countyFIPS": 1001, "County Name": "A", "State": "AL", "StateFIPS": 1,
           "2020-03-04": 30, "2020-03-01": 0, "2020-03-02": 10}
    wide_tbl = pd.DataFrame([rec])
    pop = pd.DataFrame({"countyFIPS": [1001], "County Name": ["A"], "State": ["AL"],
                        "population": [100_000]})
    cd = build_county_data(wide_tbl, wide_tbl, pop)
    s = cd.cases_per100k[1001]
    assert list(s.index) == list(pd.date_range("2020-03-01", "2020-03-04"))
    assert list(s) == [0, 10, 0, 20]          # missing 03-03: 0; 03-04 carries the increment
    assert cd.filled_dates == (pd.Timestamp("2020-03-03"),)
    raw = build_county_data(wide_tbl, wide_tbl, pop, complete_calendar=False)
    assert list(raw.cases_per100k[1001]) == [0, 10, 20]   # sorted, but no added row


def test_real_files_have_14_filled_dates_and_a_complete_calendar():
    cd = build_county_data(*read_usafacts(DATA_DIR))
    assert len(cd.filled_dates) == 14
    assert cd.filled_dates[0] == pd.Timestamp("2023-05-14")
    assert pd.Timestamp("2023-05-30") in cd.filled_dates and pd.Timestamp("2023-06-11") in cd.filled_dates
    idx = cd.cases_per100k.index
    assert (idx.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
