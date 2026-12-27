"""Simulated NWP outages for the robustness part of E2 (experiment E2o).

The archive has no missing runs, so gap filling can only be judged on gaps we
make ourselves. Outages are applied to whole GFS runs, as they happen in
operation (a run not delivered, or delivered without some fields), and only
to the runs that feed the test block. Training and validation stay clean.

Only causal fillers are compared here: each one uses information that was
available at issue time. Time interpolation and the bidirectional LSTM of E2
look at values after the gap and are left out on purpose.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# name: (share of runs hit, longest burst in runs, share of variables lost per hit run)
SCENARIOS = {
    "runs10": (0.10, 4, 1.0),    # isolated lost runs, up to one day
    "runs30": (0.30, 8, 1.0),    # long outages, up to two days
    "vars30": (0.30, 1, 0.25),   # runs delivered without a quarter of the fields
}
FILLERS = ("none", "prevrun", "lag24", "mean", "knn", "prevrun_knn")
_STAT = re.compile(r"(_kc)?_(c|m3|s3|m9|s9)$")


def base_var(col: str) -> str:
    return _STAT.sub("", col.removeprefix("nwp_"))


def mask_runs(gfs: pd.DataFrame, scenario: str, start: pd.Timestamp, end: pd.Timestamp,
              seed: int, runs: np.ndarray | None = None) -> pd.DataFrame:
    """Copy of the GFS table with the hit runs (or some of their variables) set to NaN.

    Pass runs (the run list of another table) to hit the same runs in a second
    table, such as the long-lead store.
    """
    rate, burst, frac = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    feats = [c for c in gfs.columns if c not in ("run", "lead_h", "valid")]
    runs = np.sort(gfs["run"].unique() if runs is None else runs)
    runs = runs[(runs >= start) & (runs < end)]
    n = len(runs)
    hit = np.zeros(n, bool)
    while n and hit.mean() < rate:
        s = rng.integers(0, n)
        hit[s:s + rng.integers(1, burst + 1)] = True
    out = gfs.copy()
    if frac >= 1:
        out.loc[out["run"].isin(runs[hit]), feats] = np.nan
        return out
    bases = sorted({base_var(c) for c in feats})
    k = max(1, round(frac * len(bases)))
    for r in runs[hit]:
        lost = set(rng.choice(bases, k, replace=False))
        cols = [c for c in feats if base_var(c) in lost]
        out.loc[out["run"] == r, cols] = np.nan
    return out


def prevrun_fill(nwp: pd.DataFrame, older: pd.DataFrame, where: np.ndarray) -> pd.DataFrame:
    """Per cell, take the value of an older run where the current one is missing.

    Call it with runs 6 h, 12 h, ... older in turn to get the newest run that
    has the value, which is what an operational system does after an outage.
    """
    out = nwp.copy()
    cols = [c for c in nwp.columns if c != "nwp_lead_h"]
    miss = out[cols].isna().to_numpy() & where[:, None]
    whole = where & out[cols].isna().all(axis=1).to_numpy() & older[cols].notna().any(axis=1).to_numpy()
    vals = out[cols].to_numpy()
    vals[miss] = older[cols].to_numpy()[miss]
    out[cols] = vals
    out.loc[whole, "nwp_lead_h"] = older.loc[whole, "nwp_lead_h"].to_numpy()
    return out


def lag_fill(nwp: pd.DataFrame, step: pd.Timedelta, where: np.ndarray, days: int = 3) -> pd.DataFrame:
    """Value at the same time on the previous day, then two days back, and so on."""
    out = nwp.copy()
    cols = [c for c in nwp.columns if c != "nwp_lead_h"]
    lag = int(pd.Timedelta("1D") / step)
    vals = out[cols].to_numpy()
    for d in range(1, days + 1):
        miss = np.isnan(vals) & where[:, None]
        if not miss.any():
            break
        prev = np.full_like(vals, np.nan)
        prev[d * lag:] = vals[:-d * lag]
        vals[miss] = prev[miss]
    out[cols] = vals
    return out


def score(filled: pd.DataFrame, clean: pd.DataFrame, lost: np.ndarray, var: pd.Series) -> pd.DataFrame:
    """MSE on the cells the outage removed, divided by the training variance."""
    cols = [c for c in clean.columns if c != "nwp_lead_h"]
    f, c = filled[cols].to_numpy(), clean[cols].to_numpy()
    rows = []
    for j, col in enumerate(cols):
        m = lost[:, j] & ~np.isnan(c[:, j])
        if m.any():
            got = ~np.isnan(f[m, j])
            mse = float(np.mean((f[m, j][got] - c[m, j][got]) ** 2)) if got.any() else np.nan
            rows.append({"var": col, "n": int(m.sum()), "filled": float(got.mean()), "mse": mse,
                         "nmse": mse / var[col] if var[col] > 0 else np.nan})
    return pd.DataFrame(rows)
