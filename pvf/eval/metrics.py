"""Point and interval scores. Power is already divided by capacity, so RMSE is nRMSE."""
from __future__ import annotations

import numpy as np
import pandas as pd


def point(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    m = ~(np.isnan(y) | np.isnan(yhat))
    y, yhat = y[m], yhat[m]
    if len(y) == 0:
        return {"n": 0, "nrmse": np.nan, "nmae": np.nan, "mbe": np.nan, "r2": np.nan}
    e = yhat - y
    ss = ((y - y.mean()) ** 2).sum()
    return {
        "n": int(len(y)),
        "nrmse": float(np.sqrt(np.mean(e ** 2))),
        "nmae": float(np.mean(np.abs(e))),
        "mbe": float(np.mean(e)),
        "r2": float(1 - (e ** 2).sum() / ss) if ss > 0 else np.nan,
    }


def skill(rmse: float, rmse_ref: float) -> float:
    return float(1 - rmse / rmse_ref) if rmse_ref > 0 else np.nan


def pinball(y: np.ndarray, q: np.ndarray, levels: list[float]) -> float:
    """Mean pinball loss over quantile levels; q has one column per level."""
    m = ~np.isnan(y)
    d = y[m, None] - q[m]
    tau = np.asarray(levels)[None, :]
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def interval(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> dict[str, float]:
    m = ~(np.isnan(y) | np.isnan(lo) | np.isnan(hi))
    y, lo, hi = y[m], lo[m], hi[m]
    width = hi - lo
    # Winkler / interval score
    score = width + 2 / alpha * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return {"picp": float(np.mean((y >= lo) & (y <= hi))), "pinaw": float(np.mean(width)),
            "winkler": float(np.mean(score)), "nominal": 1 - alpha}


def table(pred: pd.DataFrame, by: list[str], min_elev: float) -> pd.DataFrame:
    """Point metrics per group, only where the sun is above min_elev at target."""
    d = pred[pred["sol_elev"] > min_elev]
    out = d.groupby(by, observed=True).apply(lambda g: pd.Series(point(g["y"].to_numpy(), g["yhat"].to_numpy())))
    return out.reset_index()
