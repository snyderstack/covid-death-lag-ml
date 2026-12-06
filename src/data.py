"""Load USAFacts county COVID-19 data and turn it into daily rates per 100,000.

USAFacts publishes *cumulative* counts in "wide" format: one row per county, one
column per date. This module

1. reads the case, death, and population CSVs from ``data/``,
2. matches the three files on county FIPS code (never on county name, because
   names repeat across states, e.g. Adams County PA and Adams County IL),
3. differences the cumulative counts into daily new counts,
4. sets negative daily values (data corrections) to zero and counts how many
   such days each county had, and
5. divides by population to get daily new cases and deaths per 100,000.

Output tables are "long in time": rows are dates, columns are FIPS codes.

Calendar policy: dates are sorted and the daily calendar is completed. The
USAFacts files skip 14 dates (2023-05-14 and 2023-05-30 to 2023-06-11). On a
missing date the cumulative count is carried forward, so the date gets zero
new reports and the next reported date carries the whole increment (as it did
before completion). This keeps "one row = one calendar day", which the lag
shifts and the peak method's smoothing rely on. It is a bookkeeping choice and
says nothing about what was actually reported on the missing dates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CASES_FILE = "covid_confirmed_usafacts.csv"
DEATHS_FILE = "covid_deaths_usafacts.csv"
POPULATION_FILE = "covid_county_population_usafacts.csv"

ID_COLUMNS = ["countyFIPS", "County Name", "State", "StateFIPS"]
PER = 100_000
MAX_NEGATIVE_DAYS = 10  # PLAN.md: flag counties with more than this many corrections


@dataclass
class CountyData:
    """Daily per-100k series for every matched county.

    Attributes
    ----------
    cases_per100k, deaths_per100k :
        DataFrames indexed by date (DatetimeIndex), one column per county FIPS
        (int). Both have exactly the same rows and columns.
    counties :
        One row per county, indexed by FIPS, with columns ``name``, ``state``,
        ``population``, ``neg_case_days``, ``neg_death_days``. The last two
        count the days on which the cumulative count went *down* (a correction)
        and the daily value was therefore set to zero (counted over all dates).
    negative_cases, negative_deaths :
        True/False tables shaped like ``cases_per100k``: True on the days that
        were negative before being set to zero. Used by :func:`correction_flags`
        to count corrections inside a chosen date range.
    """

    cases_per100k: pd.DataFrame
    deaths_per100k: pd.DataFrame
    counties: pd.DataFrame
    negative_cases: pd.DataFrame | None = None
    negative_deaths: pd.DataFrame | None = None
    filled_dates: tuple = ()

    def fips(self, name: str, state: str) -> int:
        """Look up a county's FIPS code from its name and two-letter state code.

        ``name`` may include or omit the word "County" ("Cook" or "Cook County").
        Raises ``KeyError`` unless exactly one county matches.
        """
        target = name.strip().lower()
        names = self.counties["name"].str.lower()
        in_state = self.counties["state"] == state.upper()
        hits = self.counties.index[
            in_state & ((names == target) | (names == f"{target} county"))
        ]
        if len(hits) != 1:
            raise KeyError(f"{len(hits)} counties match {name!r}, {state!r}")
        return int(hits[0])


def read_usafacts(data_dir: str | Path = "data"):
    """Read the three raw USAFacts CSVs and return them unchanged (as DataFrames)."""
    data_dir = Path(data_dir)
    cases = pd.read_csv(data_dir / CASES_FILE)
    deaths = pd.read_csv(data_dir / DEATHS_FILE)
    # The population file starts with a byte-order mark; utf-8-sig strips it.
    population = pd.read_csv(data_dir / POPULATION_FILE, encoding="utf-8-sig")
    return cases, deaths, population


def _wide_to_time_by_fips(wide: pd.DataFrame, complete_calendar: bool = True) -> pd.DataFrame:
    """Wide USAFacts table -> DataFrame with dates as rows and FIPS as columns.

    Dates are sorted. With ``complete_calendar`` (default) every missing date
    between the first and last is added with the cumulative count carried
    forward (see the module docstring). ``complete_calendar=False`` keeps the
    file's own dates; it exists only to reproduce the dashboard, which does
    not complete the calendar.
    """
    out = wide.set_index("countyFIPS").drop(
        columns=[c for c in ID_COLUMNS if c != "countyFIPS"]
    )
    out = out.T
    out.index = pd.to_datetime(out.index)
    if out.index.has_duplicates:
        raise ValueError("duplicate dates in USAFacts table")
    out = out.sort_index()
    if complete_calendar:
        out = out.reindex(pd.date_range(out.index.min(), out.index.max(), freq="D")).ffill()
    out.index.name = "date"
    out.columns.name = "fips"
    return out


def missing_dates(wide: pd.DataFrame) -> list:
    """Dates absent from a wide USAFacts table, between its first and last date."""
    dates = pd.to_datetime([c for c in wide.columns if c not in ID_COLUMNS])
    return list(pd.date_range(dates.min(), dates.max(), freq="D").difference(dates))


def daily_from_cumulative(cumulative: pd.DataFrame):
    """Turn cumulative counts into daily new counts.

    ``cumulative`` has dates as rows and counties as columns. The first day's
    daily value is its cumulative value (everything reported "so far").

    Returns
    -------
    daily : DataFrame, same shape, with negative values set to zero.
    negative_days : Series, number of days per county that were negative before
        being set to zero.
    """
    daily, negative = _daily_and_negative_mask(cumulative)
    return daily, negative.sum().astype(int)


def _daily_and_negative_mask(cumulative: pd.DataFrame):
    """Daily counts with negatives set to zero, plus a True/False table of where
    the negatives were."""
    daily = cumulative.diff()
    daily.iloc[0] = cumulative.iloc[0]
    negative = daily < 0
    # Decision (PLAN.md): a negative day is a correction of earlier over-counting
    # and is set to zero. Side effect: the daily values add up to slightly more
    # than the final cumulative total. Counties with many corrections are
    # flagged by correction_flags(), not removed.
    daily = daily.mask(negative, 0)
    return daily, negative


def build_county_data(
    cases: pd.DataFrame, deaths: pd.DataFrame, population: pd.DataFrame,
    complete_calendar: bool = True,
) -> CountyData:
    """Match the three raw tables on FIPS and compute daily per-100k rates.

    A county is kept if it appears in all three tables, has a non-zero FIPS,
    and has a population above zero. FIPS 0 rows are USAFacts' "Statewide
    Unallocated" buckets (cases not assigned to a county); they have no
    population, so a per-capita rate is undefined for them.
    """
    for label, df in [("cases", cases), ("deaths", deaths), ("population", population)]:
        real = df.loc[df["countyFIPS"] != 0, "countyFIPS"]
        if real.duplicated().any():
            dups = sorted(real[real.duplicated()].unique())
            raise ValueError(f"duplicate FIPS in {label} table: {dups[:10]}")

    date_cols_cases = [c for c in cases.columns if c not in ID_COLUMNS]
    date_cols_deaths = [c for c in deaths.columns if c not in ID_COLUMNS]
    if date_cols_cases != date_cols_deaths:
        raise ValueError("case and death files have different date columns")

    pop = population.set_index("countyFIPS")["population"]
    keep = (
        set(cases["countyFIPS"]) & set(deaths["countyFIPS"]) & set(pop[pop > 0].index)
    ) - {0}
    keep = sorted(keep)

    cum_cases = _wide_to_time_by_fips(cases, complete_calendar)[keep]
    cum_deaths = _wide_to_time_by_fips(deaths, complete_calendar)[keep]
    filled = tuple(missing_dates(cases)) if complete_calendar else ()
    daily_cases, negmask_cases = _daily_and_negative_mask(cum_cases)
    daily_deaths, negmask_deaths = _daily_and_negative_mask(cum_deaths)
    neg_cases = negmask_cases.sum().astype(int)
    neg_deaths = negmask_deaths.sum().astype(int)

    pop_keep = pop.loc[keep]
    cases_per100k = daily_cases / pop_keep * PER  # divides each column by its population
    deaths_per100k = daily_deaths / pop_keep * PER

    meta = cases.set_index("countyFIPS").loc[keep, ["County Name", "State"]]
    counties = pd.DataFrame(
        {
            "name": meta["County Name"].str.strip(),
            "state": meta["State"].str.strip(),
            "population": pop_keep,
            "neg_case_days": neg_cases,
            "neg_death_days": neg_deaths,
        }
    )
    counties.index.name = "fips"
    return CountyData(
        cases_per100k, deaths_per100k, counties, negmask_cases, negmask_deaths, filled
    )


def correction_flags(
    data: CountyData, start=None, end=None, max_days: int = MAX_NEGATIVE_DAYS
) -> pd.DataFrame:
    """Count negative-correction days between ``start`` and ``end`` (inclusive).

    Returns one row per county with ``neg_case_days``, ``neg_death_days``,
    ``neg_any_days`` (distinct dates with a negative case *or* death
    correction; a date with both counts once) and ``many_corrections`` (True
    if the case or the death count is above ``max_days``).
    """
    neg_c = data.negative_cases.loc[start:end]
    neg_d = data.negative_deaths.loc[start:end]
    cases = neg_c.sum().astype(int)
    deaths = neg_d.sum().astype(int)
    any_day = (neg_c | neg_d).sum().astype(int)
    out = pd.DataFrame({"neg_case_days": cases, "neg_death_days": deaths,
                        "neg_any_days": any_day})
    out["many_corrections"] = (cases > max_days) | (deaths > max_days)
    out.index.name = "fips"
    return out


def load_county_data(data_dir: str | Path = "data", complete_calendar: bool = True) -> CountyData:
    """Read the USAFacts files from ``data_dir`` and return a :class:`CountyData`."""
    return build_county_data(*read_usafacts(data_dir), complete_calendar=complete_calendar)


def daily_reassigning_corrections(cumulative) -> np.ndarray:
    """Sensitivity alternative to clipping (not used for the main estimates).

    Daily increments in which each negative increment (a downward revision of
    the cumulative count) is set to zero *and* subtracted from the most recent
    earlier positive increments, working backwards until it is used up. The
    daily values then add up to the net cumulative change, unlike clipping,
    which keeps the earlier over-count. The true dates of the over-counted
    cases or deaths are unknown; this is one plausible assignment.
    """
    cum = np.asarray(cumulative, dtype=float)
    inc = np.diff(np.concatenate([[0.0], cum]))
    for i in np.where(inc < 0)[0]:
        need = -inc[i]
        inc[i] = 0.0
        j = i - 1
        while need > 0 and j >= 0:
            take = min(inc[j], need)
            inc[j] -= take
            need -= take
            j -= 1
    return inc


def load_cumulative(data_dir: str | Path = "data"):
    """Raw cumulative cases and deaths (dates as rows, FIPS as columns), before
    differencing or clipping. Used for the correction-handling sensitivity check."""
    cases, deaths, _ = read_usafacts(data_dir)
    return _wide_to_time_by_fips(cases), _wide_to_time_by_fips(deaths)  # calendar completed
