"""Row-wise models: linear, kernel, neighbours, forests and boosting."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from pvf.models.base import QUANTILES, Fold, Model, daytime

KCS_MIN_CS = 0.05   # as in dataset.clear_sky_index: below this the index is noise (weight ~0 anyway)


class Sk(Model):
    """scikit-learn regressor behind a median imputer and a scaler.

    Kinds listed in GRID pick those settings on the daytime validation tail
    (the MLP overfits the wide NWP feature set with the sklearn default L2).
    """

    GRID = {"mlp": {"alpha": [1e-4, 1e-2, 1.0, 10.0]}}

    def __init__(self, kind: str, max_rows: int | None = None, **params):
        self.kind, self.max_rows, self.params = kind, max_rows, params
        self.stochastic = kind in ("rf", "mlp", "svr")
        self.chosen = None

    def _estimator(self, seed: int, n_jobs: int, **over):
        from sklearn import ensemble, linear_model, neighbors, neural_network, svm
        p = {**self.params, **over}
        if self.kind == "ridge":
            return linear_model.Ridge(**{"alpha": 1.0, **p})
        if self.kind == "knn":
            return neighbors.KNeighborsRegressor(**{"n_neighbors": 20, "weights": "distance", "n_jobs": n_jobs, **p})
        if self.kind == "svr":
            return svm.SVR(**{"C": 1.0, "epsilon": 0.01, "gamma": "scale", **p})
        if self.kind == "mlp":
            return neural_network.MLPRegressor(**{"hidden_layer_sizes": (128, 64), "early_stopping": True,
                                                  "max_iter": 300, "random_state": seed, **p})
        if self.kind == "rf":
            return ensemble.RandomForestRegressor(**{"n_estimators": 300, "min_samples_leaf": 5, "max_features": 0.33,
                                                     "n_jobs": n_jobs, "random_state": seed, **p})
        raise ValueError(self.kind)

    def fit(self, fold: Fold):
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        d = daytime(fold.fit)
        if self.max_rows and len(d) > self.max_rows:
            d = d.sample(self.max_rows, random_state=fold.seed)
        self.cols = fold.features
        X, y = d[self.cols].to_numpy(float), d["y"].to_numpy(float)
        grid = {k: v for k, v in self.GRID.get(self.kind, {}).items() if k not in self.params}
        v = daytime(fold.val)
        options = [dict(zip(grid, c)) for c in itertools.product(*grid.values())] if grid and len(v) else [{}]
        best = None
        for over in options:
            pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                                 self._estimator(fold.seed, fold.n_jobs, **over))
            pipe.fit(X, y)
            err = np.mean((pipe.predict(v[self.cols].to_numpy(float)) - v["y"].to_numpy(float)) ** 2) \
                if len(options) > 1 else 0.0
            if best is None or err < best[0]:
                best = (err, pipe, over)
        _, self.pipe, over = best
        self.chosen = over or None
        return self

    def predict(self, rows, fold):
        return self.pipe.predict(rows[self.cols].to_numpy(float))


class LGBM(Model):
    """LightGBM on power, or on the clear-sky index with target="kcs".

    The kcs model fits y / sol_cs with weights sol_cs**2, so its loss is still
    the squared error in power, and maps back with yhat = kcs_hat * sol_cs.
    Trees cannot form the product of a lagged index and the clear-sky curve,
    which is what persistence does at the first steps.
    """
    stochastic = True

    def __init__(self, objective: str = "regression", quantiles: bool = False, target: str = "p", **params):
        self.objective, self.params, self.target = objective, params, target
        self.quantiles = QUANTILES if quantiles else None

    def _model(self, fold: Fold, **extra):
        import lightgbm as lgb
        p = {"n_estimators": 3000, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 40,
             "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0,
             "random_state": fold.seed, "n_jobs": fold.n_jobs, "verbose": -1, **self.params, **extra}
        return lgb.LGBMRegressor(**p)

    def _xyw(self, rows: pd.DataFrame):
        if self.target == "p":
            return rows[self.cols], rows["y"].to_numpy(float), None
        cs = rows["sol_cs"].to_numpy(float)
        keep = cs > KCS_MIN_CS
        rows, cs = rows[keep], cs[keep]
        return rows[self.cols], np.clip(rows["y"].to_numpy(float) / cs, 0, 2), cs ** 2

    def _fit_one(self, fold: Fold, **extra):
        import lightgbm as lgb
        X, y, w = self._xyw(daytime(fold.fit))
        Xv, yv, wv = self._xyw(daytime(fold.val))
        m = self._model(fold, **extra)
        m.fit(X, y, sample_weight=w, eval_X=(Xv,), eval_y=(yv,), eval_sample_weight=None if wv is None else [wv],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        return m

    def fit(self, fold: Fold):
        self.cols = fold.features
        if self.quantiles:
            self.models = [self._fit_one(fold, objective="quantile", alpha=q) for q in self.quantiles]
        else:
            self.model = self._fit_one(fold, objective=self.objective)
        return self

    def predict(self, rows, fold):
        X = rows[self.cols]
        scale = 1.0 if self.target == "p" else rows["sol_cs"].to_numpy(float)
        if self.quantiles:
            return np.column_stack([m.predict(X) for m in self.models]) * np.reshape(scale, (-1, 1))
        return self.model.predict(X) * scale

    @property
    def booster(self):
        return self.model


class XGB(Model):
    stochastic = True

    def __init__(self, **params):
        self.params = params

    def fit(self, fold: Fold):
        import xgboost as xgb
        self.cols = fold.features
        fit, val = daytime(fold.fit), daytime(fold.val)
        p = {"n_estimators": 3000, "learning_rate": 0.03, "max_depth": 8, "subsample": 0.8,
             "colsample_bytree": 0.8, "min_child_weight": 5, "tree_method": "hist",
             "early_stopping_rounds": 100, "random_state": fold.seed, "n_jobs": fold.n_jobs, **self.params}
        self.model = xgb.XGBRegressor(**p)
        self.model.fit(fit[self.cols], fit["y"], eval_set=[(val[self.cols], val["y"])], verbose=False)
        return self

    def predict(self, rows, fold):
        return self.model.predict(rows[self.cols])
