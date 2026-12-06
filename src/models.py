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


def _align(X: pd.DataFrame, values, name: str) -> pd.Series:
    """Line ``values`` up with the rows of ``X``.

    A pandas Series is aligned by index (county FIPS): it must contain exactly
    the same counties as ``X``, in any order. Anything else (list, array) is
    taken in the order of ``X`` and must have the same length.
    """
    if isinstance(values, pd.Series):
        if values.index.has_duplicates:
            raise ValueError(f"{name} has duplicate index values")
        if set(values.index) != set(X.index):
            raise ValueError(f"{name} index does not contain the same counties as X")
        return values.reindex(X.index)
    values = np.asarray(values)
    if len(values) != len(X):
        raise ValueError(f"{name} has {len(values)} values but X has {len(X)} rows")
    return pd.Series(values, index=X.index)


def run_nested_cv(X: pd.DataFrame, y, groups, seed: int = SEED):
    """Nested, state-grouped cross-validation of every model.

    ``X`` is indexed by county (FIPS, unique). ``y`` and ``groups`` may be
    Series indexed by county, in which case they are aligned to ``X`` by index
    (a different set of counties is an error), or plain arrays in ``X``'s row
    order.

    Returns
    -------
    per_fold : DataFrame, one row per (model, fold): n_test, n_test_states,
        MAE, R2 (computed on that fold's test counties), best_params.
    predictions : DataFrame indexed by ``X``'s county index, one out-of-fold
        prediction column per model, plus ``fold`` and ``y``.
    """
    if X.index.has_duplicates:
        raise ValueError("X has duplicate county index values")
    y_s = _align(X, y, "y").astype(float)
    g_s = _align(X, groups, "groups")
    index = X.index
    Xp = X.reset_index(drop=True)            # positional from here on
    yp = y_s.reset_index(drop=True)
    gp = g_s.to_numpy()
    folds = outer_folds(gp, seed=seed)
    preds = pd.DataFrame({"y": yp, "fold": -1})
    rows = []
    for name, (est, grid) in model_specs(seed).items():
        preds[name] = np.nan
        for k, (tr, te) in enumerate(folds):
            if grid is None:
                model = est.fit(Xp.iloc[tr], yp.iloc[tr])
                best = {}
            else:
                search = GridSearchCV(est, grid, cv=inner_cv(seed),
                                      scoring="neg_mean_absolute_error", n_jobs=1)
                search.fit(Xp.iloc[tr], yp.iloc[tr], groups=gp[tr])
                model, best = search.best_estimator_, search.best_params_
            p = model.predict(Xp.iloc[te])
            preds.loc[te, name] = p
            preds.loc[te, "fold"] = k
            rows.append({"model": name, "fold": k, "n_test": len(te),
                         "n_test_states": len(set(gp[te])),
                         "MAE": mean_absolute_error(yp.iloc[te], p),
                         "R2": r2_score(yp.iloc[te], p), "best_params": best})
    preds.index = index
    return pd.DataFrame(rows), preds


def overall_scores(predictions: pd.DataFrame, models=None) -> pd.DataFrame:
    """MAE and R^2 of the pooled out-of-fold predictions for each model."""
    models = models or [c for c in predictions.columns if c not in ("y", "fold")]
    return pd.DataFrame({m: {"MAE": mean_absolute_error(predictions["y"], predictions[m]),
                             "R2": r2_score(predictions["y"], predictions[m])}
                         for m in models}).T
