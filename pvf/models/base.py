from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pvf.data.dataset import PlantData, Regime

QUANTILES = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]


@dataclass
class Fold:
    """Everything a model sees for one plant (or plant group), one test block and one seed."""
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    reg: Regime
    fit: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    features: list[str]
    seed: int = 0
    data: dict[int, PlantData] = field(default_factory=dict)
    n_jobs: int = 4


class Model:
    """Point forecaster. predict returns an array aligned with the given rows.

    Quantile models return a 2-D array with one column per level in QUANTILES.
    """
    stochastic = False
    quantiles: list[float] | None = None

    def fit(self, fold: Fold) -> "Model":
        return self

    def predict(self, rows: pd.DataFrame, fold: Fold) -> np.ndarray:
        raise NotImplementedError


def daytime(rows: pd.DataFrame) -> pd.DataFrame:
    """Training rows: target observed and sun above the horizon."""
    return rows[rows["y"].notna() & (rows["sol_elev"] > 0)]


def finish(pred: np.ndarray, rows: pd.DataFrame, cap: float = 1.3) -> np.ndarray:
    """Night is zero and power stays within [0, cap]."""
    pred = np.clip(pred, 0, cap)
    night = (rows["sol_elev"].to_numpy() <= 0)
    if pred.ndim == 1:
        pred[night] = 0
    else:
        pred[night, :] = 0
        pred.sort(axis=1)
    return pred
