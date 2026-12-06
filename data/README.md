# Data

## Committed input files

These four files are tracked in the repository:

| File | Source |
|------|--------|
| `covid_confirmed_usafacts.csv` | USAFacts county-level cumulative confirmed cases |
| `covid_deaths_usafacts.csv` | USAFacts county-level cumulative deaths |
| `covid_county_population_usafacts.csv` | USAFacts county population |
| `ahrf2023.csv` | HRSA Area Health Resources File, 2022–2023 |

## Vaccination data (not committed)

The county vaccination CSV (`COVID-19_Vaccinations_in_the_United_States,County_*.csv`)
is too large to commit. Download it from the data release:

https://github.com/snyderstack/covid_dashboard/releases/tag/v2.1-data

and place it in this `data/` folder. It stays untracked (all other CSVs and zips are gitignored).
