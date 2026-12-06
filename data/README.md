# Data

## Committed input files

These four files are tracked in the repository:

| File | Source |
|------|--------|
| `covid_confirmed_usafacts.csv` | USAFacts county-level cumulative confirmed cases |
| `covid_deaths_usafacts.csv` | USAFacts county-level cumulative deaths |
| `covid_county_population_usafacts.csv` | USAFacts county population |
| `ahrf2023.csv` | HRSA Area Health Resources File, 2022–2023 |

## Sources and credit

- **USAFacts**, US COVID-19 cases and deaths by county (confirmed cases, deaths, and county
  population files): https://usafacts.org/visualizations/coronavirus-covid-19-spread-map/
  (in December 2026 this link forwards to the USAFacts COVID-19 overview page).
- **Health Resources and Services Administration (HRSA)**, Area Health Resources Files (AHRF),
  2022–2023 release: https://data.hrsa.gov/topics/health-workforce/ahrf (in December 2026
  this link forwards to the HRSA Health Workforce Explorer, which hosts the AHRF).

The same files feed my COVID-19 county dashboard (https://github.com/snyderstack/covid_dashboard),
which this project extends.

## Vaccination data (not committed)

The county vaccination CSV (`COVID-19_Vaccinations_in_the_United_States,County_*.csv`)
is too large to commit. Download it from the data release:

https://github.com/snyderstack/covid_dashboard/releases/tag/v2.1-data

and place it in this `data/` folder. It stays untracked (all other CSVs and zips are gitignored).

## Processing notes

- **Calendar.** The USAFacts case and death files skip 14 dates: 2023-05-14 and 2023-05-30
  through 2023-06-11. `src/data.py` sorts the dates and completes the daily calendar, carrying
  the cumulative count forward over a missing date. That date gets zero new reports and the
  next reported date carries the whole increment. Lag shifts and the peak method's smoothing
  assume one row per calendar day. The study period (2020-06 to 2021-07) has no missing dates,
  so only full-series steps are affected. Filling changes 4 peak-method estimates among the
  kept counties (e.g., Williamson County, IL). This is a bookkeeping choice, not knowledge of
  what was reported on those dates.
- **Population vintage.** Rates and the 50,000-resident cutoff use
  `covid_county_population_usafacts.csv`, which holds **2019** population estimates: all
  3,142 counties equal the AHRF 2019 population estimate (`f1198419` in the 2019-2020 AHRF),
  and the total is 328,239,523 (checked by the independent review and re-checked
  2026-12-06). Using 2020 census counts instead would move 11 counties above the cutoff and 10
  below it (re-checked). AHRF-based
  features use the 2020 census count as their denominator.
