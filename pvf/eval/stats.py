"""Diebold-Mariano with the Harvey-Leybourne-Newbold correction, and Holm."""
from __future__ import annotations

import numpy as np
from scipy import stats


def _hac_var(d: np.ndarray, lag: int) -> float:
    n = len(d)
    d = d - d.mean()
    v = d @ d / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        v += 2 * w * (d[k:] @ d[:-k]) / n
    return v


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1) -> dict[str, float]:
    """Two-sided DM test on the loss of each period. A negative stat means a is better.

    h is the forecast horizon in periods; the long-run variance uses h-1
    Newey-West lags and the statistic gets the HLN small-sample factor.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 10:
        return {"dm": np.nan, "p": np.nan, "n": n, "mean_diff": np.nan}
    var = _hac_var(d, max(h - 1, 0))
    if var <= 0:
        return {"dm": np.nan, "p": np.nan, "n": n, "mean_diff": float(d.mean())}
    dm = d.mean() / np.sqrt(var / n)
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * k
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"dm": float(stat), "p": float(p), "n": n, "mean_diff": float(d.mean())}


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (NaNs are left alone)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    adj = np.empty(m)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (m - i) * pv[j])
        adj[j] = min(running, 1.0)
    out[ok] = adj
    return out
