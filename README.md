# covid-death-lag-ml
Predicting county-level COVID-19 case-to-death delays from demographic, healthcare, and vaccination features with scikit-learn. Extension of my physics senior thesis at Gettysburg College.

Data come from my COVID-19 county dashboard: https://github.com/snyderstack/covid_dashboard

Status: in progress. See `PLAN.md` for the question, decisions, and progress, and `HANDOFF.md`
for the log of each work session.

## Layout
- `data/`       input files (USAFacts and AHRF CSVs are committed; vaccination CSV is downloaded separately; see `data/README.md`)
- `notebooks/`  step-by-step exploration, one notebook per stage
- `src/`        reusable code once a notebook step is settled
- `tests/`      checks that the pipeline must pass
- `results/`    saved outputs, each tagged with the commit that produced it
- `prompts/`    the instructions given to each AI agent

## Setup
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```
