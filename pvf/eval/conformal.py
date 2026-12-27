"""Split-conformal calibration of quantile forecasts (CQR) and of point forecasts."""
from __future__ import annotations

import numpy as np


def _qhat(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(scores[~np.isnan(scores)])
    n = len(s)
    if n == 0:
        return np.nan
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(s[k - 1])


def cqr(lo_cal, hi_cal, y_cal, lo, hi, alpha: float, groups_cal=None, groups=None):
    """Widen (or shrink) [lo, hi] so the calibration set reaches 1 - alpha coverage.

    With groups (e.g. lead), each group gets its own correction.
    """
    score = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    if groups_cal is None:
        q = _qhat(score, alpha)
        return lo - q, hi + q
    lo, hi = lo.astype(float).copy(), hi.astype(float).copy()
    for g in np.unique(groups):
        q = _qhat(score[groups_cal == g], alpha)
        m = groups == g
        lo[m] -= q
        hi[m] += q
    return lo, hi


def residual_interval(yhat_cal, y_cal, yhat, alpha: float, groups_cal=None, groups=None):
    """Symmetric interval from absolute calibration residuals."""
    score = np.abs(y_cal - yhat_cal)
    if groups_cal is None:
        q = _qhat(score, alpha)
        return yhat - q, yhat + q
    lo, hi = np.full(len(yhat), np.nan), np.full(len(yhat), np.nan)
    for g in np.unique(groups):
        q = _qhat(score[groups_cal == g], alpha)
        m = groups == g
        lo[m], hi[m] = yhat[m] - q, yhat[m] + q
    return lo, hi


def online(lo, hi, y, issue, target_end, alpha: float, q0: float = 0.0, gamma: float = 0.005, groups=None):
    """Online quantile tracking on top of [lo, hi] (Angelopoulos et al., 2023).

    The offset q moves by gamma * (miss - alpha) each time a target is
    observed, and a forecast only uses misses whose target ended by its issue
    time, as it would run live. One offset per group (e.g. lead).
    """
    n = len(y)
    groups = np.zeros(n, int) if groups is None else np.asarray(groups)
    q = {g: q0 for g in np.unique(groups)}
    used = np.empty(n)
    by_issue = np.argsort(issue, kind="stable")
    by_end = np.argsort(target_end, kind="stable")
    j = 0
    done = np.zeros(n, bool)
    for i in by_issue:
        while j < n and target_end[by_end[j]] <= issue[i]:
            k = by_end[j]
            if done[k] and not np.isnan(y[k]):
                miss = float(y[k] < lo[k] - used[k] or y[k] > hi[k] + used[k])
                q[groups[k]] += gamma * (miss - alpha)
            j += 1
        used[i] = q[groups[i]]
        done[i] = True
    return lo - used, hi + used
