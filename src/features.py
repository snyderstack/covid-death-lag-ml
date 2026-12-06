"""County features from the Area Health Resources File (data/ahrf2023.csv).

Column names were located with the dashboard's ahrf_loader.py
(https://github.com/snyderstack/covid_dashboard), which reads the same file.
That loader uses 2021 values and has no overall poverty or uninsured column,
so this module picks the 2020 vintage of each variable (closest to the
2020-06 to 2021-05 study period) and adds the two missing ones:

    feature              AHRF column(s)                                   notes
    pct_65plus           popn_est_ge65_20 / cens_popn_20 * 100             share aged 65+
    poverty_pct          pers_povty_pct_20                                 all ages
    log10_density        log10(popn_densty_per_squr_mi_20)                 people / sq mi
    pcp_per_100k         phys_nf_prim_care_pc_exc_rsdt_20 / cens_popn_20   non-federal,
                                                                          patient-care primary
                                                                          care physicians,
                                                                          excl. hospital
                                                                          residents and
                                                                          physicians aged 75+ (*)
    uninsured_pct_lt65   pers_noins_lt65_pct_20                            AHRF has under-65 only
    beds_per_100k        hosp_beds_20 / cens_popn_20                       all hospital beds

(*) Definition as verified by the independent review (reviews/independent_review.md,
section C) against the AHRF 2022-2023 technical dictionary: non-federal physicians in
patient care, primary care specialties, excluding hospital residents and physicians aged
75 and over. The dictionary itself is not in this repository.

Density is log-transformed because it spans four orders of magnitude; a raw
value would let a handful of cities dominate a linear model.

The feature table contains only identifiers (fips, state) and these six
columns: nothing derived from cases, deaths, or lags.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AHRF_FILE = "ahrf2023.csv"
AHRF_COLUMNS = [
    "fips_st_cnty", "cens_popn_20", "popn_est_ge65_20", "pers_povty_pct_20",
    "popn_densty_per_squr_mi_20", "phys_nf_prim_care_pc_exc_rsdt_20", "hosp_beds_20",
    "pers_noins_lt65_pct_20",
]
FEATURES = ["pct_65plus", "poverty_pct", "log10_density", "pcp_per_100k",
            "uninsured_pct_lt65", "beds_per_100k"]


def build_features(fips_state: pd.Series, data_dir: str | Path = "data") -> pd.DataFrame:
    """Feature table for the given counties.

    ``fips_state`` is a Series indexed by FIPS (int) whose values are the
    two-letter state codes (e.g. ``data.counties["state"]``). Returns a
    DataFrame indexed by fips with columns ``state`` + FEATURES, one row per
    requested county. Raises if any requested county is missing from AHRF.
    """
    a = pd.read_csv(Path(data_dir) / AHRF_FILE, usecols=AHRF_COLUMNS,
                    encoding="latin-1", low_memory=False)
    a["fips"] = pd.to_numeric(a["fips_st_cnty"], errors="coerce").astype("Int64")
    a = a.dropna(subset=["fips"]).set_index("fips")
    if a.index.duplicated().any():
        raise ValueError("duplicate FIPS in AHRF")
    missing = set(fips_state.index) - set(a.index)
    if missing:
        raise KeyError(f"{len(missing)} counties missing from AHRF, e.g. {sorted(missing)[:5]}")
    a = a.loc[list(fips_state.index)]
    pop = a["cens_popn_20"].astype(float)
    out = pd.DataFrame({
        "state": fips_state.values,
        "pct_65plus": a["popn_est_ge65_20"].to_numpy() / pop.to_numpy() * 100,
        "poverty_pct": a["pers_povty_pct_20"].to_numpy(dtype=float),
        "log10_density": np.log10(a["popn_densty_per_squr_mi_20"].to_numpy(dtype=float)),
        "pcp_per_100k": a["phys_nf_prim_care_pc_exc_rsdt_20"].to_numpy() / pop.to_numpy() * 1e5,
        "uninsured_pct_lt65": a["pers_noins_lt65_pct_20"].to_numpy(dtype=float),
        "beds_per_100k": a["hosp_beds_20"].to_numpy() / pop.to_numpy() * 1e5,
    }, index=pd.Index(list(fips_state.index), name="fips"))
    return out
