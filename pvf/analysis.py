"""Numbers quoted in the text of the article that are not in its tables.

    python -m pvf.analysis

ageing.csv    monthly nRMSE of the long block (one fit for the whole block) next to
              the rolling folds (refitted every quarter), on the same issue times
oracle.csv    weights per lead fixed on validation, updated online, and chosen on the
              test block itself (only a bound, it could not be used to forecast)
weights.csv   mean weight of the second component per lead, fixed and online
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pvf import config, report
from pvf.blend import EXP, best_weights, component, simplex
from pvf.run import log, plan

PARTS = ["E1/lgbm", "E5/chronos2"]
MODELS = PARTS + ["E5/chronos2_ft", f"{EXP}/blend_chronos", f"{EXP}/blend_chronos_w60"]
KEY = ["plant", "seed", "issue", "lead"]


def load(regime: str, spec: str, fold: str, seeds: list[int]) -> pd.DataFrame | None:
    exp, model = spec.split("/")
    d = component(exp, regime, model, fold, seeds)
    return None if d is None else report._day(d[d["split"] == "test"])


def plant_mean(d: pd.DataFrame, col: str = "yhat", by: list[str] | None = None):
    """nRMSE per plant and seed, then averaged, as in the main tables."""
    by = by or []
    se = d.assign(se=(d[col] - d["y"]) ** 2).groupby(by + ["plant", "seed"])["se"].mean()
    r = np.sqrt(se)
    return r.groupby(by).mean() if by else float(r.mean())


def ageing(regimes, seeds) -> pd.DataFrame:
    rows = []
    for regime in regimes:
        long = {m: load(regime, m, "long", seeds) for m in MODELS}
        roll = {m: pd.concat([load(regime, m, f, seeds) for f in ("f2", "f3")]) for m in MODELS}
        plants = set.intersection(*(set(d["plant"].unique()) for d in [*long.values(), *roll.values()]))
        for m in MODELS:
            a = long[m][long[m]["plant"].isin(plants)]
            b = roll[m][roll[m]["plant"].isin(plants)][KEY + ["yhat"]].rename(columns={"yhat": "yroll"})
            j = a.merge(b, on=KEY, how="inner")
            j["month"] = j["target"].dt.strftime("%Y-%m")
            for what, col in (("long", "yhat"), ("refit", "yroll")):
                for month, v in plant_mean(j, col, ["month"]).items():
                    rows.append({"regime": regime, "model": m.split("/")[1], "fit": what, "month": month, "nrmse": v})
                rows.append({"regime": regime, "model": m.split("/")[1], "fit": what, "month": "all",
                             "nrmse": plant_mean(j, col)})
        log("ageing", regime, "plants", sorted(plants))
    return pd.DataFrame(rows)


def oracle(regimes, folds, seeds) -> pd.DataFrame:
    grid = simplex(len(PARTS))
    keep = []
    for regime in regimes:
        for fold in folds:
            parts = [load(regime, m, fold, seeds) for m in PARTS]
            t = parts[0].merge(parts[1][KEY + ["yhat"]], on=KEY, suffixes=("@0", "@1"))
            for name in ("blend_chronos", "blend_chronos_w60"):
                b = load(regime, f"{EXP}/{name}", fold, seeds)[KEY + ["yhat"]]
                t = t.merge(b.rename(columns={"yhat": name}), on=KEY)
            P = t[["yhat@0", "yhat@1"]].to_numpy(float)
            y = t["y"].to_numpy(float)
            t["oracle"] = np.nan
            for lead in np.unique(t["lead"]):
                m = (t["lead"] == lead).to_numpy()
                t.loc[m, "oracle"] = P[m] @ best_weights(P[m], y[m], grid)
            keep.append(t.assign(regime=regime, fold=fold))
        log("oracle", regime)
    d = pd.concat(keep, ignore_index=True)
    d["block"] = np.where(d["fold"] == "long", "long", "rolling")
    cols = {"lgbm": "yhat@0", "chronos2": "yhat@1", "fixed": "blend_chronos", "online": "blend_chronos_w60",
            "oracle": "oracle"}
    return pd.DataFrame({k: plant_mean(d, c, ["block", "regime"]) for k, c in cols.items()}).reset_index()


def weights(regimes) -> pd.DataFrame:
    out = []
    for regime in regimes:
        for name, kind in (("blend_chronos", "fixed"), ("blend_chronos_w60", "online")):
            w = pd.read_csv(config.results_dir(EXP, regime, name, "weights.csv"))
            w["block"] = np.where(w["fold"] == "long", "long", "rolling")
            g = w.groupby(["block", "lead"])[PARTS[1]].agg(["mean", "min", "max"]).reset_index()
            out.append(g.assign(regime=regime, kind=kind))
    return pd.concat(out, ignore_index=True)


def main():
    e = plan()[EXP]
    out = config.results_dir("report", "analysis")
    out.mkdir(parents=True, exist_ok=True)
    weights(e["regimes"]).to_csv(out / "weights.csv", index=False)
    oracle(e["regimes"], e["folds"], e["seeds"]).to_csv(out / "oracle.csv", index=False)
    ageing(e["regimes"], e["seeds"]).to_csv(out / "ageing.csv", index=False)


if __name__ == "__main__":
    main()
