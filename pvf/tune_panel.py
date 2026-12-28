"""Small validation search for the neuralforecast models of E5.

Each configuration is trained on the data before the validation window of a
fold (with its own early-stopping tail) and scored on that window: daytime
nRMSE pooled over plants. The test blocks are not used.

    python -m pvf.tune_panel [--models nhits tft patchtst] [--regimes id1h da] [--folds f1 f3]

Output: results/_tune/nf_val.csv, one row per run, appended as they finish.
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd

from pvf import config
from pvf.models.base import finish
from pvf.models.panel import NF
from pvf.run import KEEP, Task, plan, plant_data

GRID = {"scaler_type": ["robust", "standard", "identity"], "loss": ["mae", "mse"]}


def score(kind: str, regime: str, fold: str, cfg: dict, seed: int = 0) -> tuple[float, int, float]:
    ev = config.load()["evaluation"]
    val_days = ev["val_days"]
    _, start, _ = next(f for f in config.folds() if f[0] == fold)
    vstart = start - pd.Timedelta(days=val_days)
    task = Task("E5", regime, kind, "")
    datas = {}
    for p in config.load()["plants"]:
        d = plant_data(p, task)
        if (vstart - d.grid[~np.isnan(d.p)].min()).days >= plan()["E5"]["min_train_days"]:
            datas[p] = d
    t0 = time.time()
    pred = NF(kind, scaler=cfg["scaler_type"], loss=cfg["loss"]).run(datas, vstart, start, val_days, seed)
    sec = time.time() - t0
    se, n = 0.0, 0
    for p, d in datas.items():
        rows = d.rows()
        r = rows[(rows["issue"] >= vstart) & (rows["issue"] < start)][KEEP]
        m = r.merge(pred[pred["plant"] == p].drop(columns="plant"), on=["issue", "lead"], how="left")
        m["yhat"] = finish(m["yhat"].to_numpy(float), m)
        ok = (m["sol_elev"] > ev["min_elevation_deg"]) & m["y"].notna() & m["yhat"].notna()
        se += float(((m.loc[ok, "yhat"] - m.loc[ok, "y"]) ** 2).sum())
        n += int(ok.sum())
    return float(np.sqrt(se / n)), n, sec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["nhits", "tft", "patchtst"])
    ap.add_argument("--regimes", nargs="*", default=["id1h", "da"])
    ap.add_argument("--folds", nargs="*", default=["f1", "f3"])
    args = ap.parse_args()
    dest = config.results_dir("_tune", "nf_val.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(dest) if dest.exists() else pd.DataFrame(columns=["model", "regime", "fold", "scaler_type", "loss"])
    keys = set(map(tuple, done[["model", "regime", "fold", "scaler_type", "loss"]].astype(str).to_numpy()))
    for kind, regime, fold in itertools.product(args.models, args.regimes, args.folds):
        for vals in itertools.product(*GRID.values()):
            cfg = dict(zip(GRID, vals))
            if (kind, regime, fold, cfg["scaler_type"], cfg["loss"]) in keys:
                continue
            nrmse, n, sec = score(kind, regime, fold, cfg)
            row = pd.DataFrame([dict(model=kind, regime=regime, fold=fold, **cfg, nrmse=nrmse, n=n, sec=round(sec))])
            row.to_csv(dest, mode="a", header=not dest.exists(), index=False)
            print(row.to_string(index=False, header=False), flush=True)
    res = pd.read_csv(dest)
    print(res.groupby(["model", "scaler_type", "loss"])["nrmse"].mean().unstack().round(4))


if __name__ == "__main__":
    main()
