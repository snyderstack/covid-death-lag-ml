"""Confirmatory models: is the county lag predictable from county features?

Four models, all evaluated the same way:
- ``mean``:   predict the training-fold mean lag for every test county (baseline)
- ``linear``: linear regression on standardized features
- ``forest``: random forest (light tuning)
- ``boost``:  gradient boosting (light tuning)

Evaluation (PLAN.md): outer GroupKFold by state, 5 folds, seed 42, so no state
is ever in both the training and the test part of a fold. Tuning is *nested*:
for each outer fold, hyperparameters are chosen by an inner GroupKFold by
state on the training part only, so tuning never sees the outer test fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 4


def outer_folds(groups, n_splits: int = OUTER_FOLDS, seed: int = SEED):
    """List of (train_idx, test_idx) for the outer state-grouped folds."""
    groups = np.asarray(groups)
    cv = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(groups)), groups=groups))


def inner_cv(seed: int = SEED):
    return GroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)


def model_specs(seed: int = SEED) -> dict:
    """name -> (estimator, parameter grid or None). Grids are deliberately small."""
    return {
        "mean": (DummyRegressor(strategy="mean"), None),
        "linear": (make_pipeline(StandardScaler(), LinearRegression()), None),
        "forest": (RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1),
                   {"max_depth": [3, 6, None], "min_samples_leaf": [5, 20]}),
        "boost": (GradientBoostingRegressor(random_state=seed),
                  {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1],
                   "max_depth": [2, 3]}),
    }


def run_nested_cv(X: pd.DataFrame, y: pd.Series, groups: pd.Series, seed: int = SEED):
    """Nested, state-grouped cross-validation of every model.

    Returns
    -------
    per_fold : DataFrame, one row per (model, fold): n_test, n_test_states,
        MAE, R2 (computed on that fold's test counties), best_params.
    predictions : DataFrame indexed like X, one out-of-fold prediction column
        per model, plus ``fold`` and ``y``.
    """
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=float))
    groups = np.asarray(groups)
    folds = outer_folds(groups, seed=seed)
    preds = pd.DataFrame({"y": y, "fold": -1})
    rows = []
    for name, (est, grid) in model_specs(seed).items():
        preds[name] = np.nan
        for k, (tr, te) in enumerate(folds):
            if grid is None:
                model = est.fit(X.iloc[tr], y.iloc[tr])
                best = {}
            else:
                search = GridSearchCV(est, grid, cv=inner_cv(seed),
                                      scoring="neg_mean_absolute_error", n_jobs=1)
                search.fit(X.iloc[tr], y.iloc[tr], groups=groups[tr])
                model, best = search.best_estimator_, search.best_params_
            p = model.predict(X.iloc[te])
            preds.loc[te, name] = p
            preds.loc[te, "fold"] = k
            rows.append({"model": name, "fold": k, "n_test": len(te),
                         "n_test_states": len(set(groups[te])),
                         "MAE": mean_absolute_error(y.iloc[te], p),
                         "R2": r2_score(y.iloc[te], p), "best_params": best})
    return pd.DataFrame(rows), preds


def overall_scores(predictions: pd.DataFrame, models=None) -> pd.DataFrame:
    """MAE and R^2 of the pooled out-of-fold predictions for each model."""
    models = models or [c for c in predictions.columns if c not in ("y", "fold")]
    return pd.DataFrame({m: {"MAE": mean_absolute_error(predictions["y"], predictions[m]),
                             "R2": r2_score(predictions["y"], predictions[m])}
                         for m in models}).T
