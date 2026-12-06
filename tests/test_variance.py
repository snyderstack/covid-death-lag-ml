"""Tests for the ICC estimator and the cluster bootstrap."""

import numpy as np
import pandas as pd
import pytest

from src.variance import cluster_bootstrap, icc_oneway, spearman, within_group

SEED = 42


def simulate(n_groups, per_group, sd_state, sd_county, seed=SEED, unequal=False):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        u = rng.normal(0, sd_state)
        n = int(rng.integers(2, 2 * per_group)) if unequal else per_group
        for _ in range(n):
            rows.append({"state": f"S{g}", "y": 20 + u + rng.normal(0, sd_county)})
    return pd.DataFrame(rows)


def test_icc_recovers_half_when_components_are_equal():
    df = simulate(400, 20, sd_state=5, sd_county=5)
    assert icc_oneway(df["y"], df["state"])["icc"] == pytest.approx(0.5, abs=0.05)


def test_icc_with_unequal_group_sizes():
    df = simulate(400, 15, sd_state=3, sd_county=6, unequal=True)  # true ICC = 9/45 = 0.2
    assert icc_oneway(df["y"], df["state"])["icc"] == pytest.approx(0.2, abs=0.05)


def test_icc_near_zero_without_group_effect():
    df = simulate(300, 10, sd_state=0, sd_county=5)
    assert icc_oneway(df["y"], df["state"])["icc"] < 0.05


def test_icc_matches_hand_computation_balanced():
    # two groups of two: means 1 and 5, grand mean 3
    df = pd.DataFrame({"state": ["A", "A", "B", "B"], "y": [0.0, 2.0, 4.0, 6.0]})
    # MSB = 2*(4+4)/1 = 16, MSW = (1+1+1+1)/2 = 2, n0 = 2 -> var_state = 7, ICC = 7/9
    res = icc_oneway(df["y"], df["state"])
    assert res["var_state"] == pytest.approx(7.0)
    assert res["var_county"] == pytest.approx(2.0)
    assert res["icc"] == pytest.approx(7 / 9)


def test_cluster_bootstrap_is_reproducible_and_brackets_estimate():
    df = simulate(40, 10, sd_state=4, sd_county=4)
    stat = lambda d: icc_oneway(d["y"], d["state"])["icc"]
    a = cluster_bootstrap(df, stat, n_boot=200)
    b = cluster_bootstrap(df, stat, n_boot=200)
    assert a == b
    est, lo, hi = a
    assert lo <= est <= hi


def test_within_group_removes_state_means():
    df = pd.DataFrame({"state": ["A", "A", "B", "B"], "x": [1.0, 3.0, 10.0, 14.0]})
    out = within_group(df, ["x"])
    assert out["x"].tolist() == [-1.0, 1.0, -2.0, 2.0]
    assert spearman(pd.DataFrame({"x": [1, 2, 3], "y": [3, 2, 1]}), "x", "y") == pytest.approx(-1)
