"""Variance split (state vs county-within-state) and clustered bootstrap.

The intraclass correlation (ICC) answers: what share of the variation in a
county quantity is shared by counties in the same state? It comes from a
random-intercept model,

    lag[county in state s] = overall mean + u_s + e_county,
    u_s ~ (0, sigma_state^2),   e ~ (0, sigma_county^2),
    ICC = sigma_state^2 / (sigma_state^2 + sigma_county^2),

estimated here with the classic one-way ANOVA (method-of-moments) formulas,
which handle states with different numbers of counties. This avoids adding a
mixed-model package to requirements.txt.

Confidence intervals use a *cluster* bootstrap: whole states are resampled
with replacement, because counties in the same state are not independent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SEED = 42


def icc_oneway(values, groups) -> dict:
    """ANOVA estimate of the variance components and ICC.

    Returns dict with ``icc``, ``var_state``, ``var_county``, ``n``, ``k``
    (number of groups). ``var_state`` is truncated at 0 (a negative estimate
    means no detectable state-level variation).
    """
    df = pd.DataFrame({"y": np.asarray(values, dtype=float), "g": np.asarray(groups)})
    n_total = len(df)
    sizes = df.groupby("g")["y"].size()
    means = df.groupby("g")["y"].mean()
    k = len(sizes)
    grand = df["y"].mean()
    ss_between = float((sizes * (means - grand) ** 2).sum())
    ss_within = float(((df["y"] - df["g"].map(means)) ** 2).sum())
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n_total - k)
    n0 = (n_total - (sizes ** 2).sum() / n_total) / (k - 1)
    var_state = max((ms_between - ms_within) / n0, 0.0)
    var_county = ms_within
    return {"icc": var_state / (var_state + var_county), "var_state": var_state,
            "var_county": var_county, "n": n_total, "k": k}


def cluster_bootstrap(df: pd.DataFrame, stat, group_col: str = "state",
                      n_boot: int = 2000, seed: int = SEED, level: float = 0.95):
    """Percentile confidence interval for ``stat(df)`` by resampling groups.

    ``stat`` takes a DataFrame and returns a float. Each bootstrap sample
    draws as many groups as there are, with replacement; a group drawn twice
    is relabelled so it counts as two separate groups.
    Returns (estimate, low, high).
    """
    rng = np.random.default_rng(seed)
    groups = df[group_col].unique()
    by_group = {g: d for g, d in df.groupby(group_col)}
    estimates = []
    for _ in range(n_boot):
        draw = rng.choice(groups, size=len(groups), replace=True)
        parts = [by_group[g].assign(**{group_col: f"{g}#{i}"}) for i, g in enumerate(draw)]
        estimates.append(stat(pd.concat(parts, ignore_index=True)))
    alpha = (1 - level) / 2
    lo, hi = np.nanquantile(estimates, [alpha, 1 - alpha])
    return float(stat(df)), float(lo), float(hi)


def spearman(df: pd.DataFrame, x: str, y: str) -> float:
    return float(spearmanr(df[x], df[y]).statistic)


def within_group(df: pd.DataFrame, cols, group_col: str = "state") -> pd.DataFrame:
    """Subtract each group's mean from ``cols`` (county deviation from its state)."""
    out = df.copy()
    for c in cols:
        out[c] = out[c] - out.groupby(group_col)[c].transform("mean")
    return out
