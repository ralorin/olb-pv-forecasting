"""Feature rankings for E3: boosting gain, mutual information and permutation importance."""
from __future__ import annotations

import numpy as np
import pandas as pd

from pvf.models.base import Fold, daytime


def _lgbm(fold: Fold, cols: list[str]):
    from pvf.models.tabular import LGBM
    f = Fold(**{**fold.__dict__, "features": cols})
    return LGBM().fit(f).model


def rank(method: str, fold: Fold, cols: list[str], max_rows: int = 20000) -> pd.Series:
    """Importance per feature, sorted from most to least important."""
    if method == "gain":
        m = _lgbm(fold, cols)
        imp = m.booster_.feature_importance(importance_type="gain")
    elif method == "mi":
        from sklearn.feature_selection import mutual_info_regression
        d = daytime(fold.fit)
        d = d.sample(min(max_rows, len(d)), random_state=fold.seed)
        x = d[cols].fillna(d[cols].median()).fillna(0).to_numpy()
        imp = mutual_info_regression(x, d["y"].to_numpy(), random_state=fold.seed)
    elif method == "perm":
        from sklearn.inspection import permutation_importance
        m = _lgbm(fold, cols)
        v = daytime(fold.val)
        v = v.sample(min(max_rows // 2, len(v)), random_state=fold.seed)
        r = permutation_importance(m, v[cols], v["y"], n_repeats=3, random_state=fold.seed,
                                   scoring="neg_mean_squared_error", n_jobs=1)
        imp = r.importances_mean
    else:
        raise ValueError(method)
    return pd.Series(np.asarray(imp, float), index=cols).sort_values(ascending=False)


def jaccard(a: list[str], b: list[str]) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else np.nan
