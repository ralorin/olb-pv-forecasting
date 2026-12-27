"""E9: lead-wise convex blend of forecasts already saved by other experiments.

    python -m pvf.blend [--regimes id1h ...] [--blends blend_sat ...]

For every fold and lead, the weights (non-negative, summing to one, on a 0.05
grid) minimise the daytime squared error on that fold's validation window,
pooled over plants and seeds, and are then applied to the test block. Nothing
is retrained and the test rows are never used to choose the weights. Some
components stopped early on the same validation window, which makes the
weights slightly optimistic for them; the test scores are not affected.

If every component carries the quantile columns (q0.05 ... q0.95), the
weights minimise the mean pinball loss over those levels instead, and the
quantiles are averaged with them (each component is monotone in the level, so
the blend is too). The point forecast is then the blended median.

With a window (in days), the weights are also refreshed once per day inside
the test block: for the issues of day D they minimise the same loss over the
rows whose target was observed in the window before D 00:00 (a target counts
as observed one step after its time stamp). On the first test day this is the
validation window itself, so the online blend starts from the static weights
and then follows the errors of the block as they become known.

Reference combinations, point forecasts only and weights from the validation
window, set with {parts: [...], method: ...}: "equal" (plain mean), "select"
(the single best component per lead), "invmse" (weights proportional to the
inverse validation MSE, Bates and Granger) and "ols" (unconstrained least
squares with intercept per lead, clipped at zero). The default, "grid", is the
convex blend above.

Components are "<exp>/<model>" in configs/plan.yaml, either as a list or as
{parts: [...], window: days} for the online variant. A component saved with a
single seed (a deterministic model) is reused for every seed of the others.
Output: results/E9/<regime>/<blend>/<plant>_<fold>_s<seed>.parquet, read by
pvf.report like any other model, and weights.csv next to them.
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from pvf import config, report
from pvf.eval import metrics
from pvf.models.base import QUANTILES
from pvf.run import KEEP, log, plan

EXP = "E9"
STEP = 0.05
KEY = ["plant", "seed", "split", "issue", "lead"]
QCOLS = [f"q{q:g}" for q in QUANTILES]


def simplex(k: int, step: float = STEP) -> np.ndarray:
    """Every weight vector on the grid with non-negative entries summing to one."""
    n = round(1 / step)
    pts = [c for c in itertools.product(range(n + 1), repeat=k - 1) if sum(c) <= n]
    return np.array([[*c, n - sum(c)] for c in pts], float) / n


def best_weights(P: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Grid point with the lowest squared error of P @ w against y."""
    A, b = P.T @ P, P.T @ y
    sse = np.einsum("mi,ij,mj->m", grid, A, grid) - 2 * grid @ b
    return grid[int(np.argmin(sse))]


METHODS = ("grid", "equal", "select", "invmse", "ols")


def lead_weights(P: np.ndarray, y: np.ndarray, grid: np.ndarray, method: str = "grid") -> np.ndarray:
    """Point-forecast weights for one lead from validation rows P (rows, components);
    for "ols" the first entry is the intercept."""
    k = P.shape[1]
    if method == "grid":
        return best_weights(P, y, grid)
    if method == "equal":
        return np.full(k, 1 / k)
    if method == "select":
        return best_weights(P, y, np.eye(k))
    if method == "invmse":
        inv = 1 / ((P - y[:, None]) ** 2).mean(0)
        return inv / inv.sum()
    if method == "ols":
        return np.linalg.lstsq(np.column_stack([np.ones(len(y)), P]), y, rcond=None)[0]
    raise ValueError(method)


def best_weights_pinball(Q: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Grid point with the lowest mean pinball loss; Q is (rows, levels, components)."""
    loss = [metrics.pinball(y, Q @ w, QUANTILES) for w in grid]
    return grid[int(np.argmin(loss))]


def row_loss(g: pd.DataFrame, col: dict, quant: bool, grid: np.ndarray, chunk: int = 32) -> np.ndarray:
    """(rows, grid points): squared error of the blend, or its pinball loss averaged over levels."""
    y = g["y"].to_numpy(float)
    if not quant:
        return (g[col["yhat"]].to_numpy(float) @ grid.T - y[:, None]) ** 2
    Q = np.stack([g[col[q]].to_numpy(float) for q in QCOLS], 1)
    tau = np.array(QUANTILES)
    out = []
    for i in range(0, len(grid), chunk):
        d = y[:, None, None] - np.einsum("nlk,gk->ngl", Q, grid[i:i + chunk])
        out.append(np.maximum(tau * d, (tau - 1) * d).mean(-1))
    return np.concatenate(out, 1)


def online_weights(table, col, quant, grid, window, static, elev):
    """Weights for every test row from the rows observed in the window before its issue day,
    and the same weights as a table per (day, lead)."""
    rest = (table["split"] == "test").to_numpy()
    test = table[rest]
    step = pd.Series(np.sort(table["target"].unique())).diff().min()
    hist = table[(table["sol_elev"] > elev) & table["y"].notna()]
    hist = hist.dropna(subset=[c for cs in col.values() for c in cs])
    origin = min(hist["target"].min(), test["issue"].min()).floor("D")
    known = (((hist["target"] + step).dt.ceil("D") - origin) // pd.Timedelta("1D")).to_numpy()
    iday = ((test["issue"].dt.floor("D") - origin) // pd.Timedelta("1D")).to_numpy()
    days = np.unique(iday)
    k = grid.shape[1]
    w = np.empty((len(test), k))
    rows = []
    for lead in np.unique(test["lead"]):
        sel = (test["lead"] == lead).to_numpy()
        fallback = static.get(lead, np.full(k, 1 / k))
        h = (hist["lead"] == lead).to_numpy()
        if not h.any():
            w[sel] = fallback
            continue
        L = row_loss(hist[h], col, quant, grid)
        n = max(known[h].max(), days.max()) + 2
        S = pd.DataFrame(L).groupby(known[h]).sum().reindex(range(n), fill_value=0).to_numpy()
        cnt = np.bincount(known[h], minlength=n)
        C, N = np.vstack([np.zeros(len(grid)), S.cumsum(0)]), np.concatenate([[0], cnt.cumsum()])
        Wd = {}
        for d in days:   # known day in (d - window, d]
            lo, hi = max(d - window + 1, 0), d + 1
            Wd[d] = grid[int(np.argmin(C[hi] - C[lo]))] if N[hi] > N[lo] else fallback
            rows.append({"day": origin + pd.Timedelta(days=int(d)), "lead": lead, **dict(enumerate(Wd[d]))})
        w[sel] = np.stack([Wd[d] for d in iday[sel]])
    return rest, w, pd.DataFrame(rows)


def combine(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mean of the components available on each row (w is per row or shared);
    plain mean of the available ones if all of them have zero weight."""
    ok = ~np.isnan(P)
    w = np.broadcast_to(w, P.shape)
    den = (ok * w).sum(1)
    num = (np.where(ok, P, 0) * w).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(ok, P, 0).sum(1) / ok.sum(1)
        return np.where(den > 0, num / den, mean)


def component(exp: str, regime: str, model: str, fold: str, seeds: list[int]) -> pd.DataFrame | None:
    parts = []
    for info in report.files(exp):
        if info["regime"] == regime and info["model"] == model and info["fold"] == fold:
            d = pd.read_parquet(info["path"])
            d = d[d["plant"] == info["plant"]]   # pooled models save every donor's validation rows
            cols = KEEP + ["split", "yhat"] + [c for c in QCOLS if c in d.columns]
            parts.append(d[cols].assign(seed=info["seed"]))
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    if d["seed"].nunique() == 1:
        d = pd.concat([d.assign(seed=s) for s in seeds], ignore_index=True)
    return d[d["seed"].isin(seeds)]


def blend_fold(regime: str, comps: list[str], fold: str, seeds: list[int],
               window: int | None = None, method: str = "grid") -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Blended rows and the weights per lead (per day and lead if online) for one fold,
    or None if a component is missing."""
    if method not in METHODS or (window and method != "grid"):
        raise SystemExit(f"method {method!r} {'with a window ' if window else ''}is not supported")
    parts = []
    for c in comps:
        exp, model = c.split("/")
        d = component(exp, regime, model, fold, seeds)
        if d is None:
            return None
        if not (d["split"] == "val").any():
            raise SystemExit(f"{c} {regime} {fold} has no validation rows; rerun it with the current pvf.run")
        parts.append(d)
    quant = method == "grid" and all(set(QCOLS) <= set(d.columns) for d in parts)
    out = ["yhat"] + (QCOLS if quant else [])
    table = None
    for i, d in enumerate(parts):
        d = d.rename(columns={c: f"{c}@{i}" for c in out})
        new = [f"{c}@{i}" for c in out]
        table = d[KEEP + ["split", "seed"] + new] if table is None else table.merge(d[KEY + new], on=KEY, how="inner")
    k = len(comps)
    col = {c: [f"{c}@{i}" for i in range(k)] for c in out}
    grid = simplex(k)
    elev = config.load()["evaluation"]["min_elevation_deg"]
    val = table[(table["split"] == "val") & (table["sol_elev"] > elev) & table["y"].notna()]
    val = val.dropna(subset=[c for cs in col.values() for c in cs])
    W = {}
    for lead, g in val.groupby("lead"):
        y = g["y"].to_numpy(float)
        if quant:
            Q = np.stack([g[col[q]].to_numpy(float) for q in QCOLS], 1)
            W[lead] = best_weights_pinball(Q, y, grid)
        else:
            W[lead] = lead_weights(g[col["yhat"]].to_numpy(float), y, grid, method)
    equal = np.full(k, 1 / k)   # leads with no daytime validation rows
    if method == "ols":
        equal = np.r_[0.0, equal]
    leads = np.sort(table["lead"].unique())
    Wl = np.stack([W.get(lead, equal) for lead in leads])
    w = Wl[np.searchsorted(leads, table["lead"].to_numpy())]
    names = ["intercept"] + comps if method == "ols" else comps
    weights = pd.DataFrame(W, index=names).T.rename_axis("lead").reset_index()
    if window:
        rest, w_on, daily = online_weights(table, col, quant, grid, window, W, elev)
        w[rest] = w_on
        weights = daily.rename(columns=dict(enumerate(comps)))
    if method == "ols":   # rows missing a component fall back to the mean of the others
        P = table[col["yhat"]].to_numpy(float)
        lin = np.maximum(w[:, 0] + (np.nan_to_num(P) * w[:, 1:]).sum(1), 0)
        with np.errstate(invalid="ignore"):
            table["yhat"] = np.where(np.isnan(P).any(1), np.nanmean(P, 1), lin)
    else:
        for c in out:
            table[c] = combine(table[col[c]].to_numpy(float), w)
    if quant:
        table["yhat"] = table["q0.5"]
    return table.drop(columns=[c for cs in col.values() for c in cs]), weights.assign(fold=fold)


def run(regime: str, name: str, comps: list[str], folds: list[str], seeds: list[int], window: int | None = None,
        method: str = "grid"):
    out = config.results_dir(EXP, regime, name)
    all_w = []
    for fold in folds:
        res = blend_fold(regime, comps, fold, seeds, window, method)
        if res is None:
            log("skip", name, regime, fold, "(component missing)")
            continue
        rows, w = res
        out.mkdir(parents=True, exist_ok=True)
        for (plant, seed), g in rows.groupby(["plant", "seed"]):
            keep = KEEP + ["split", "yhat"] + [c for c in QCOLS if c in g.columns]
            g[keep].reset_index(drop=True).to_parquet(out / f"{plant}_{fold}_s{seed}.parquet")
        all_w.append(w)
        log(EXP, regime, name, fold, "weights by lead:", w[comps].round(2).to_numpy().tolist()[:3], "...")
    if all_w:
        pd.concat(all_w, ignore_index=True).to_csv(out / "weights.csv", index=False)


def main():
    e = plan()[EXP]
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", nargs="*", default=e["regimes"])
    ap.add_argument("--blends", nargs="*", default=list(e["blends"]))
    a = ap.parse_args()
    for regime in a.regimes:
        for name in a.blends:
            spec = e["blends"][name]
            if isinstance(spec, list):
                spec = {"parts": spec}
            run(regime, name, spec["parts"], e["folds"], e["seeds"], spec.get("window"), spec.get("method", "grid"))


if __name__ == "__main__":
    main()
