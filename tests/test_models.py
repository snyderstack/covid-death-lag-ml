"""Tests for the feature table and the state-grouped, nested cross-validation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV

from src import models as M
from src.features import FEATURES

ROOT = Path(__file__).resolve().parent.parent
FEATURES_CSV = ROOT / "results" / "features.csv"
TARGETS_CSV = ROOT / "results" / "lag_targets.csv"
# Name tokens (split on "_") that would mean a column came from cases, deaths, or lags.
LEAKY_TOKENS = {"lag", "xcorr", "death", "deaths", "case", "cases", "peak", "keep", "corr",
                "usable", "split", "sharpness", "gap", "neg", "r", "h1", "h2", "summer", "winter"}


def _synthetic(n_states=30, per_state=12, seed=42, signal=True):
    rng = np.random.default_rng(seed)
    states = np.repeat([f"S{i}" for i in range(n_states)], per_state)
    X = pd.DataFrame(rng.normal(size=(len(states), len(FEATURES))), columns=FEATURES)
    y = 20 + (5 * X["pct_65plus"] if signal else 0) + rng.normal(0, 1, len(states))
    return X, pd.Series(y), pd.Series(states)


# ---------------------------------------------------------------- fold leakage


def _assert_no_state_overlap(groups, folds):
    groups = np.asarray(groups)
    for tr, te in folds:
        assert set(groups[tr]).isdisjoint(set(groups[te]))
        assert len(set(tr) & set(te)) == 0


def test_outer_folds_never_share_a_state_synthetic():
    _, _, states = _synthetic()
    folds = M.outer_folds(states)
    assert len(folds) == 5
    _assert_no_state_overlap(states, folds)
    # every county is tested exactly once
    tested = np.concatenate([te for _, te in folds])
    assert sorted(tested) == list(range(len(states)))


def test_inner_folds_never_share_a_state_and_stay_inside_training_part():
    _, _, states = _synthetic()
    states = np.asarray(states)
    for tr, te in M.outer_folds(states):
        inner = list(M.inner_cv().split(np.zeros(len(tr)), groups=states[tr]))
        _assert_no_state_overlap(states[tr], inner)
        # the outer test states never appear anywhere in the inner splits
        assert set(states[tr]).isdisjoint(set(states[te]))


@pytest.mark.skipif(not TARGETS_CSV.exists(), reason="results/lag_targets.csv not built")
def test_outer_folds_never_share_a_state_on_real_kept_counties():
    t = pd.read_csv(TARGETS_CSV)
    kept = t[t["keep"]]
    folds = M.outer_folds(kept["state"].to_numpy())
    _assert_no_state_overlap(kept["state"].to_numpy(), folds)


def test_folds_are_reproducible_with_seed():
    _, _, states = _synthetic()
    a, b = M.outer_folds(states), M.outer_folds(states)
    assert all((x[1] == y[1]).all() for x, y in zip(a, b))


def test_grid_search_receives_groups(monkeypatch):
    """The inner search must be given the state labels; without them GroupKFold fails."""
    seen = {}
    original = GridSearchCV.fit

    def spy(self, X, y=None, **params):
        seen.setdefault("groups", []).append(params.get("groups"))
        return original(self, X, y, **params)

    monkeypatch.setattr(GridSearchCV, "fit", spy)
    X, y, states = _synthetic(n_states=20, per_state=6)
    M.run_nested_cv(X, y, states)
    assert seen["groups"] and all(g is not None for g in seen["groups"])


def test_nested_cv_finds_real_signal_and_mean_baseline_has_none():
    X, y, states = _synthetic(signal=True)
    per_fold, preds = M.run_nested_cv(X, y, states)
    overall = M.overall_scores(preds)
    assert overall.loc["linear", "R2"] > 0.9
    assert overall.loc["mean", "R2"] <= 0.01
    assert set(per_fold["model"]) == {"mean", "linear", "forest", "boost"}
    assert (per_fold.groupby("model").size() == 5).all()


def test_nested_cv_finds_nothing_in_pure_noise():
    X, y, states = _synthetic(signal=False)
    _, preds = M.run_nested_cv(X, y, states)
    overall = M.overall_scores(preds)
    assert (overall["R2"] < 0.05).all()


# ---------------------------------------------------------------- feature table


@pytest.mark.skipif(not FEATURES_CSV.exists(), reason="results/features.csv not built")
def test_feature_table_one_row_per_county_and_no_leakage():
    f = pd.read_csv(FEATURES_CSV)
    t = pd.read_csv(TARGETS_CSV)
    assert f["fips"].is_unique
    assert set(f["fips"]) == set(t["fips"])           # one row per eligible county
    assert list(f.columns) == ["fips", "state"] + FEATURES + ["source_commit"]
    for col in f.columns:
        assert not (set(col.lower().split("_")) & LEAKY_TOKENS), col
    assert not f[FEATURES].isna().any().any()


def test_leak_check_catches_target_columns():
    for bad in ["xcorr_lag", "r_h1", "deaths_gap", "lag_summer", "neg_case_days"]:
        assert set(bad.split("_")) & LEAKY_TOKENS, bad
    for ok in FEATURES:
        assert not (set(ok.split("_")) & LEAKY_TOKENS), ok


def test_build_features_takes_no_target_input():
    import inspect
    from src.features import build_features
    params = list(inspect.signature(build_features).parameters)
    assert params == ["fips_state", "data_dir"]


# ---------------------------------------------------------------- review B6: county identity


def _fips_indexed(seed=7):
    X, y, states = _synthetic(n_states=20, per_state=6)
    rng = np.random.default_rng(seed)
    fips = rng.choice(np.arange(1001, 60000), size=len(X), replace=False)  # nonconsecutive
    order = rng.permutation(len(X))                                         # shuffled
    X.index = fips; y.index = fips; states.index = fips
    return X.iloc[order], y.iloc[order], states.iloc[order]


def test_predictions_keep_fips_and_permuted_inputs_are_aligned():
    X, y, states = _fips_indexed()
    _, ref = M.run_nested_cv(X, y, states)
    assert list(ref.index) == list(X.index)                  # FIPS preserved, X's order
    assert (ref["y"] == y.reindex(X.index)).all()
    y_perm = y.sample(frac=1, random_state=1)                # same counties, other order
    g_perm = states.sample(frac=1, random_state=2)
    per_fold, got = M.run_nested_cv(X, y_perm, g_perm)
    pd.testing.assert_frame_equal(got, ref)


def test_mismatched_or_wrong_length_targets_are_rejected():
    X, y, states = _fips_indexed()
    with pytest.raises(ValueError, match="same counties"):
        M.run_nested_cv(X, y.iloc[1:], states)
    other = y.copy(); other.index = other.index + 100_000
    with pytest.raises(ValueError, match="same counties"):
        M.run_nested_cv(X, other, states)
    with pytest.raises(ValueError, match="values but X has"):
        M.run_nested_cv(X, y.to_numpy()[1:], states)
