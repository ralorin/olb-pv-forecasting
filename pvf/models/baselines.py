"""Reference forecasts every learned model has to beat."""
from __future__ import annotations

import numpy as np
import pandas as pd

from pvf.models.base import Fold, Model, daytime


class Persistence(Model):
    """Last observed value (intra-day) or the same hour of the last full day (day-ahead)."""

    def predict(self, rows, fold):
        col = "lag_p1" if fold.reg.kind == "intraday" else "lag_p_sameh"
        return rows[col].to_numpy(float)


def smart_kcs(rows: pd.DataFrame, kind: str) -> np.ndarray:
    if kind == "intraday":
        k = rows["lag_kcs_h"].to_numpy(float)
        return np.where(np.isnan(k), rows["lag_kcs_day"].to_numpy(float), k)
    return rows["lag_kcs_day"].to_numpy(float)


class SmartPersistence(Model):
    """Clear-sky index persistence: the last hour's index (intra-day) or yesterday's (day-ahead)."""

    def predict(self, rows, fold):
        return smart_kcs(rows, fold.reg.kind) * rows["sol_cs"].to_numpy(float)


def _keys(rows: pd.DataFrame) -> tuple[pd.MultiIndex, pd.Index]:
    t = rows["target"]
    tod = t.dt.hour * 60 + t.dt.minute
    return pd.MultiIndex.from_arrays([t.dt.month, tod]), pd.Index(tod)


class Climatology(Model):
    """Mean clear-sky index by month and time of day over the training period, times clear sky.

    Plants with less than a year of history fall back to time of day only,
    then to the overall mean, so every daytime target gets a forecast.
    """

    def fit(self, fold: Fold):
        d = daytime(pd.concat([fold.fit, fold.val]))
        d = d[d["sol_cs"] > 0.05]
        k = (d["y"] / d["sol_cs"]).clip(0, 2)
        mk, tk = _keys(d)
        self.by_month = k.groupby(mk).mean()
        self.by_time = k.groupby(tk).mean()
        self.overall = float(k.mean())
        return self

    def predict(self, rows, fold):
        mk, tk = _keys(rows)
        k = self.by_month.reindex(mk).to_numpy(float)
        k = np.where(np.isnan(k), self.by_time.reindex(tk).to_numpy(float), k)
        k = np.where(np.isnan(k), self.overall, k)
        return k * rows["sol_cs"].to_numpy(float)


class Cliper(Model):
    """Per-lead convex mix of smart persistence and climatology, weights fitted on train."""

    def fit(self, fold: Fold):
        self.clim = Climatology().fit(fold)
        self.sp = SmartPersistence()
        d = daytime(fold.fit)
        a, b, y = self.sp.predict(d, fold), self.clim.predict(d, fold), d["y"].to_numpy(float)
        self.w = {}
        for lead in np.unique(d["lead"]):
            m = (d["lead"].to_numpy() == lead) & ~np.isnan(a) & ~np.isnan(b)
            diff = a[m] - b[m]
            den = diff @ diff
            self.w[lead] = float(np.clip((y[m] - b[m]) @ diff / den, 0, 1)) if den > 0 else 0.5
        return self

    def predict(self, rows, fold):
        a, b = self.sp.predict(rows, fold), self.clim.predict(rows, fold)
        w = rows["lead"].map(self.w).fillna(0.5).to_numpy(float)
        a = np.where(np.isnan(a), b, a)
        return w * a + (1 - w) * b
