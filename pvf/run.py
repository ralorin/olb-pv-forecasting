"""Experiment runner.

    python -m pvf.run list [E1 E2 ...] [--cpu | --gpu]     one task per line
    python -m pvf.run one E1 id1h lgbm [--plants ...] [--folds ...] [--seeds ...]
    python -m pvf.run exp E1 [--regime id1h] [--cpu | --gpu]

A task is (experiment, regime, model[@variant]). Results go to
results/<exp>/<regime>/<label>/<plant>_<fold>_s<seed>.parquet and existing
files are skipped, so a task can be killed and resubmitted at any time.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from pvf import config
from pvf.data import dataset as ds
from pvf.models import registry
from pvf.models.base import QUANTILES, Fold, finish

PLAN = config.PKG / "configs" / "plan.yaml"
KEEP = ["plant", "issue", "target", "lead", "lead_h", "y", "sol_elev"]


def plan() -> dict:
    p = yaml.safe_load(PLAN.read_text())
    for e in p["experiments"].values():
        for k, v in p["defaults"].items():
            e.setdefault(k, v)
    return p["experiments"]


@dataclass(frozen=True)
class Task:
    exp: str
    regime: str
    model: str
    variant: str = ""

    @property
    def label(self) -> str:
        return f"{self.model}@{self.variant}" if self.variant else self.model

    @property
    def gpu(self) -> bool:
        return self.model in registry.GPU or self.variant in ("lstm", "adaptive", "entropy")

    def out(self, plant, fold, seed) -> Path:
        return config.results_dir(self.exp, self.regime, self.label, f"{plant}_{fold}_s{seed}.parquet")


def tasks(exps: list[str] | None = None) -> list[Task]:
    out = []
    for name, e in plan().items():
        if (exps and name not in exps) or "blends" in e:   # blends are built by pvf.blend
            continue
        for r in e["regimes"]:
            for m in e["models"]:
                if "outages" in e:
                    out += [Task(name, r, m, f"{f}+{o}") for o in e["outages"] for f in e["fillers"]]
                elif "imputers" in e:
                    out += [Task(name, r, m, v) for v in e["imputers"]]
                elif "fs_methods" in e:
                    out.append(Task(name, r, m, "all"))
                    out += [Task(name, r, m, f"{fm}{k}") for fm in e["fs_methods"] for k in e["fs_k"]]
                elif "pooled" in e:
                    out.append(Task(name, r, m))
                    out += [Task(name, r, m, v) for v in e["pooled"]]
                else:
                    out.append(Task(name, r, m))
    return out


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# data ------------------------------------------------------------------------
_CACHE: dict = {}


def plant_data(plant: int, task: Task) -> ds.PlantData:
    key = (plant, task.regime, task.variant if task.exp == "E2" else "", task.exp == "E6")
    if key not in _CACHE:
        fallback = not (task.exp == "E2" and task.variant != "prevrun")
        d = ds.PlantData.load(plant, task.regime, fallback=fallback)
        if task.exp == "E6":
            from pvf.data import cams
            d = d.with_extra(pd.read_parquet(cams.path(plant, task.regime)))
        if len(_CACHE) > 8:
            _CACHE.clear()
        _CACHE[key] = d
    return _CACHE[key]


def impute(d: ds.PlantData, task: Task, start: pd.Timestamp, seed: int) -> ds.PlantData:
    from pvf.features import imputation
    imp = imputation.make(task.variant, seed)
    if imp is None:
        return d
    train = d.nwp[d.grid < start]
    if len(train) == 0:  # plant starts inside this fold, make_fold skips it
        return d
    imp.fit(train)
    if hasattr(imp, "choice"):
        dest = config.results_dir(task.exp, task.regime, "impchoice", f"{task.variant}_{d.plant}_{start:%Y%m%d}.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps({"choice": imp.choice, "entropy": getattr(imp, "entropy", None),
                                    "threshold": getattr(imp, "threshold", None)}))
    if task.model == "lgbm" and seed == 0:
        _impscore(d, task, start, train)
    return d.with_nwp(imp.transform(d.nwp))


_GFS: dict = {}
OLDER_RUNS = 10     # E2o fallback goes back up to 60 h; the 72 h lead limit usually stops it first


def outage(d: ds.PlantData, task: Task, start: pd.Timestamp, end: pd.Timestamp, seed: int) -> ds.PlantData:
    """E2o: remove GFS runs from the test block and fill the gaps with what was known at issue time."""
    from pvf.data import gfs as gfs_mod
    from pvf.features import imputation, outages
    filler, scen = task.variant.split("+")
    if d.plant not in _GFS:
        _GFS.clear()
        _GFS[d.plant] = gfs_mod.load(d.plant)
    main = _GFS[d.plant]
    # same outages for every filler: the seed depends on plant, fold and scenario only
    mseed = d.plant * 100003 + int(f"{start:%Y%m%d}") + list(outages.SCENARIOS).index(scen) * 7919
    a = start - pd.Timedelta(days=3)
    masked = outages.mask_runs(main, scen, a, end, mseed)
    where = np.asarray((d.grid >= start) & (d.grid < end))
    clean = d.nwp
    hit = ds.nwp_grid(masked, d.grid, d.reg, fallback=False)
    nwp = clean.copy()
    nwp.loc[where] = hit.loc[where]
    cols = [c for c in nwp.columns if c != "nwp_lead_h"]
    lost = nwp[cols].isna().to_numpy() & ~clean[cols].isna().to_numpy()
    train = clean[d.grid < start]
    if len(train) == 0:
        return d.with_nwp(nwp)
    if filler.startswith("prevrun"):
        # newest older run that has the value; the long store adds leads up to 72 h
        long = gfs_mod.load(d.plant, "long")
        long = outages.mask_runs(long, scen, a, end, mseed, runs=main["run"].unique())
        both = pd.concat([masked, long], ignore_index=True)
        run = d.reg.runs(d.grid)
        for k in range(1, OLDER_RUNS + 1):
            older = gfs_mod.at_valid_times(both, d.grid + d.reg.step / 2, run - pd.Timedelta(hours=6 * k))
            older.index = d.grid
            nwp = outages.prevrun_fill(nwp, older, where)
    if filler == "lag24":
        nwp = outages.lag_fill(nwp, d.reg.step, where)
    imp = {"mean": "mean", "knn": "knn", "prevrun_knn": "knn"}.get(filler)
    if imp:
        m = imputation.make(imp, seed).fit(train)
        part = m.transform(nwp[where])
        nwp.loc[where, cols] = part[cols].to_numpy("float32")
    if seed == 0:
        dest = config.results_dir(task.exp, task.regime, "impscore", f"{task.variant}_{d.plant}_{start:%Y%m%d}.csv")
        if not dest.exists():
            s = outages.score(nwp, clean, lost, train[cols].var())
            dest.parent.mkdir(parents=True, exist_ok=True)
            s.assign(plant=d.plant, start=f"{start:%Y-%m-%d}", filler=filler, scenario=scen,
                     lost_share=float(lost[where].mean())).to_csv(dest, index=False)
    return d.with_nwp(nwp)


def _impscore(d, task, start, train):
    from pvf.features import imputation
    folds = {f[1]: f for f in config.folds(include_long=True)}
    name, a, b = folds[start]
    dest = config.results_dir(task.exp, task.regime, "impscore", f"{task.variant}_{d.plant}_{name}.csv")
    if dest.exists():
        return
    test = d.nwp[(d.grid >= a) & (d.grid < b)]
    s = imputation.score(imputation.make(task.variant), train, test)
    dest.parent.mkdir(parents=True, exist_ok=True)
    s.assign(plant=d.plant, fold=name, imputer=task.variant).to_csv(dest, index=False)


def make_fold(rows: pd.DataFrame, name, start, end, reg, seed, features, datas, n_jobs, val_days, min_days):
    sp = ds.split(rows, start, end, val_days)
    if sp["test"].empty or sp["fit"].empty:
        return None
    span = (sp["fit"]["issue"].max() - sp["fit"]["issue"].min()).days
    if span < min_days:
        return None
    return Fold(name, start, end, reg, sp["fit"], sp["val"], sp["test"], features, seed, datas, n_jobs)


def save(dest: Path, fold: Fold, model, extra: dict | None = None):
    parts = []
    for split_name, rows in (("val", fold.val), ("test", fold.test)):
        pred = finish(np.asarray(model.predict(rows, fold), float), rows)
        df = rows[KEEP].copy()
        df["split"] = split_name
        if pred.ndim == 2:
            for j, q in enumerate(QUANTILES):
                df[f"q{q:g}"] = pred[:, j]
            df["yhat"] = pred[:, QUANTILES.index(0.5)]
        else:
            df["yhat"] = pred
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dest)
    if extra:
        dest.with_suffix(".json").write_text(json.dumps(extra))


def contrib(dest: Path, fold: Fold, model):
    """TreeSHAP attributions from LightGBM itself on a daytime sample of the test block."""
    t = fold.test[(fold.test["sol_elev"] > 5) & fold.test["y"].notna()]
    t = t.sample(min(5000, len(t)), random_state=0)
    c = model.model.booster_.predict(t[model.cols], pred_contrib=True)
    df = pd.DataFrame(c[:, :-1], columns=model.cols).astype("float32")
    df["lead"] = t["lead"].to_numpy()
    df.to_parquet(dest.with_name(dest.stem + "_shap.parquet"))


# runners ---------------------------------------------------------------------
def run_one(task: Task, plants=None, folds=None, seeds=None, n_jobs=None):
    e = plan()[task.exp]
    plants = plants or config.load()["plants"]
    fold_list = [f for f in config.folds(include_long=True) if f[0] in (folds or e["folds"])]
    seeds = seeds if seeds is not None else e["seeds"]
    n_jobs = n_jobs or e["n_jobs"]
    val_days = config.load()["evaluation"]["val_days"]
    if task.model in registry.PANEL:
        return run_panel(task, plants, fold_list, seeds, val_days, e["min_train_days"])
    if "pooled" in e and task.variant in ("lopo", "all"):   # in E3 "all" means every feature
        return run_pooled(task, plants, fold_list, seeds, n_jobs, val_days, e["min_train_days"])
    proto = registry.make(task.model)
    if not proto.stochastic:
        seeds = seeds[:1]
    for plant in plants:
        todo = [(f, s) for f in fold_list for s in seeds if not task.out(plant, f[0], s).exists()]
        if not todo:
            continue
        base = plant_data(plant, task)
        for (name, start, end) in fold_list:
            for seed in seeds:
                dest = task.out(plant, name, seed)
                if dest.exists():
                    continue
                if task.exp == "E2":
                    d = impute(base, task, start, seed)
                elif task.exp == "E2o":
                    d = outage(base, task, start, end, seed)
                else:
                    d = base
                rows = d.rows()
                feats = ds.feature_columns(rows, registry.feature_groups(task.model))
                fold = make_fold(rows, name, start, end, d.reg, seed, feats, {plant: d}, n_jobs, val_days,
                                 e["min_train_days"])
                if fold is None:
                    log("skip", task.label, plant, name, "(not enough training data)")
                    break
                extra = None
                if task.exp == "E3" and task.variant != "all":
                    fold.features, extra = select(task, fold, plant)
                t0 = time.time()
                model = registry.make(task.model).fit(fold)
                if extra is None and getattr(model, "chosen", None):
                    extra = {"params": model.chosen}
                save(dest, fold, model, extra)
                if task.model in e.get("contrib", []) and seed == 0:
                    contrib(dest, fold, model)
                log(task.exp, task.regime, task.label, plant, name, f"s{seed}", f"{time.time() - t0:.0f}s")


def select(task: Task, fold: Fold, plant: int):
    from pvf.features import selection
    method = task.variant.rstrip("0123456789")
    k = int(task.variant[len(method):])
    cache = config.results_dir(task.exp, task.regime, "rank", f"{method}_{plant}_{fold.name}.json")
    if cache.exists():
        r = pd.Series(json.loads(cache.read_text()))
    else:
        r = selection.rank(method, fold, fold.features)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(r.to_dict()))
    keep = list(r.index[:k])
    return keep, {"features": keep}


def run_pooled(task, plants, fold_list, seeds, n_jobs, val_days, min_days):
    """lopo: train on the other plants only; all: train on every plant, test on each."""
    datas = {p: plant_data(p, task) for p in config.load()["plants"]}
    rows = {p: d.rows() for p, d in datas.items()}
    for (name, start, end) in fold_list:
        for seed in seeds:
            for plant in plants:
                dest = task.out(plant, name, seed)
                if dest.exists():
                    continue
                own = make_fold(rows[plant], name, start, end, datas[plant].reg, seed, [], datas, n_jobs,
                                val_days, min_days)
                if own is None:
                    continue
                donors = [p for p in datas if task.variant == "all" or p != plant]
                parts = [ds.split(rows[p], start, end, val_days) for p in donors]
                feats = ds.feature_columns(rows[plant], registry.feature_groups(task.model))
                own.fit = pd.concat([s["fit"] for s in parts], ignore_index=True)
                own.val = pd.concat([s["val"] for s in parts], ignore_index=True)
                own.features = feats
                model = registry.make(task.model).fit(own)
                save(dest, own, model)
                log(task.exp, task.regime, task.label, plant, name, f"s{seed}")


def run_panel(task, plants, fold_list, seeds, val_days, min_days):
    """Test and validation rows of a global model (pvf.blend needs both).

    The test rows come from a model that saw the data before the block, and the
    validation rows from a second one that saw the data before the validation window."""
    datas_all = {p: plant_data(p, task) for p in config.load()["plants"]}
    model = registry.make(task.model)
    if task.model.startswith("chronos2"):
        seeds = seeds[:1]

    def enough(cut):
        return {p: d for p, d in datas_all.items() if (cut - d.grid[~np.isnan(d.p)].min()).days >= min_days}

    for (name, start, end) in fold_list:
        for seed in seeds:
            if all(task.out(p, name, seed).exists() for p in plants):
                continue
            datas = enough(start)
            if not datas:
                continue
            t0 = time.time()
            vstart = start - pd.Timedelta(days=val_days)
            vdatas = enough(vstart)
            windows = [("test", start, end, model.run(datas, start, end, val_days, seed))]
            if vdatas:
                windows.insert(0, ("val", vstart, start, model.run(vdatas, vstart, start, val_days, seed)))
            for p in plants:
                if p not in datas:
                    continue
                rows = datas[p].rows()
                parts = []
                for split_name, a, b, pred in windows:
                    if p not in pred["plant"].unique():
                        continue
                    win = rows[(rows["issue"] >= a) & (rows["issue"] < b)][KEEP]
                    m = win.merge(pred[pred["plant"] == p].drop(columns="plant"), on=["issue", "lead"], how="left")
                    qcols = [c for c in m.columns if c.startswith("q")]
                    m["yhat"] = finish(m["yhat"].to_numpy(float), m)
                    for c in qcols:
                        m[c] = finish(m[c].to_numpy(float), m)
                    m["split"] = split_name
                    parts.append(m)
                if not parts:
                    continue
                dest = task.out(p, name, seed)
                dest.parent.mkdir(parents=True, exist_ok=True)
                pd.concat(parts, ignore_index=True).to_parquet(dest)
            log(task.exp, task.regime, task.label, name, f"s{seed}", f"{time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("list")
    a.add_argument("exps", nargs="*")
    g = a.add_mutually_exclusive_group()
    g.add_argument("--cpu", action="store_true")
    g.add_argument("--gpu", action="store_true")
    for name in ("one", "exp"):
        b = sub.add_parser(name)
        b.add_argument("exp")
        if name == "one":
            b.add_argument("regime")
            b.add_argument("label")
        else:
            b.add_argument("--regime")
            g = b.add_mutually_exclusive_group()
            g.add_argument("--cpu", action="store_true")
            g.add_argument("--gpu", action="store_true")
        b.add_argument("--plants", nargs="*", type=int)
        b.add_argument("--folds", nargs="*")
        b.add_argument("--seeds", nargs="*", type=int)
        b.add_argument("--n-jobs", type=int)
    args = ap.parse_args()
    if args.cmd == "list":
        for t in tasks(args.exps):
            if (args.cpu and t.gpu) or (args.gpu and not t.gpu):
                continue
            print(t.exp, t.regime, t.label)
        return
    kw = dict(plants=args.plants, folds=args.folds, seeds=args.seeds, n_jobs=args.n_jobs)
    if args.cmd == "one":
        model, _, variant = args.label.partition("@")
        run_one(Task(args.exp, args.regime, model, variant), **kw)
        return
    for t in tasks([args.exp]):
        if args.regime and t.regime != args.regime:
            continue
        if (args.cpu and t.gpu) or (args.gpu and not t.gpu):
            continue
        run_one(t, **kw)


if __name__ == "__main__":
    main()
