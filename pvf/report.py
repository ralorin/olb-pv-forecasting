"""Tables from the prediction files.

    python -m pvf.report E1 E4 E5 E6    point metrics, skill, DM tests, SHAP
    python -m pvf.report E7             intervals after conformal calibration
    python -m pvf.report E2 E3 E8       ablations

Metrics use daytime targets only (sun above evaluation.min_elevation_deg).
The rolling folds f0-f5 are pooled; the 'long' fold is reported apart.
All models of a regime are scored on the plant-fold cells they all have.
Output: results/report/*.csv
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pvf import config
from pvf.eval import conformal, metrics, stats

NAME = re.compile(r"(?P<plant>\d+)_(?P<fold>\w+?)_s(?P<seed>\d+)\.parquet$")
PROPOSED = "blend_chronos_w60"   # the proposed method (OLB), third reference of the DM tests
LEVELS = {0.1: ("q0.05", "q0.95"), 0.2: ("q0.1", "q0.9"), 0.5: ("q0.25", "q0.75")}


def files(exp: str):
    root = config.results_dir(exp)
    for f in sorted(root.glob("*/*/*.parquet")):
        m = NAME.search(f.name)
        if m and not f.name.endswith("_shap.parquet"):
            yield {"exp": exp, "regime": f.parent.parent.name, "model": f.parent.name, **m.groupdict(),
                   "seed": int(m["seed"]), "plant": int(m["plant"]), "path": f}


def _day(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["sol_elev"] > config.load()["evaluation"]["min_elevation_deg"]) & df["y"].notna()
              & df["yhat"].notna()]


def sums(exps: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Error sums per file and lead, and the per-issue loss used by the DM test."""
    acc, loss = [], []
    for info in (i for e in exps for i in files(e)):
        df = pd.read_parquet(info["path"])
        df = _day(df[df["split"] == "test"])
        if df.empty:
            continue
        e = df["yhat"] - df["y"]
        g = df.assign(se=e ** 2, ae=e.abs(), e=e, yy=df["y"] ** 2).groupby("lead")
        s = g.agg(n=("y", "size"), sse=("se", "sum"), sae=("ae", "sum"), sb=("e", "sum"), sy=("y", "sum"),
                  syy=("yy", "sum")).reset_index()
        meta = {k: v for k, v in info.items() if k != "path"}
        acc.append(s.assign(**meta))
        li = df.assign(se=e ** 2).groupby("issue")["se"].mean().rename("loss").reset_index()
        loss.append(li.assign(**meta))
    if not acc:
        raise SystemExit("no prediction files")
    return pd.concat(acc, ignore_index=True), pd.concat(loss, ignore_index=True)


CELL = ["regime", "plant", "fold"]


def common_cells(df: pd.DataFrame, what: str) -> pd.Series:
    """Mask of the rows whose (regime, plant, fold) cell every model of the regime has.

    Global models can forecast a plant whose own history is still too short for
    the per-plant models, so averaging each model over its own cells compares
    different plant sets. Cells left out are printed, so that a failed run does
    not shrink the comparison silently."""
    cells = df[CELL + ["model"]].drop_duplicates()
    have = cells.groupby(CELL)["model"].nunique()
    need = cells.groupby("regime")["model"].nunique()
    full = have[have.to_numpy() == need.reindex(have.index.get_level_values("regime")).to_numpy()].index
    left = have[~have.index.isin(full)]
    if len(left):
        print(f"{what}: cells left out (models that have them / models in the regime)")
        for (regime, plant, fold), n in left.items():
            print(f"  {regime} {plant} {fold}: {n}/{need[regime]}")
    return pd.Series(pd.MultiIndex.from_frame(df[CELL]).isin(full), index=df.index)


def scores(s: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = s.groupby(by, observed=True)[["n", "sse", "sae", "sb", "sy", "syy"]].sum()
    out = pd.DataFrame({
        "n": g["n"], "nrmse": np.sqrt(g["sse"] / g["n"]), "nmae": g["sae"] / g["n"], "mbe": g["sb"] / g["n"],
        "r2": 1 - g["sse"] / (g["syy"] - g["sy"] ** 2 / g["n"]),
    })
    return out.reset_index()


def point_tables(exps: list[str], out: Path):
    s, loss = sums(exps)
    s = s[common_cells(s, "point metrics")].copy()
    loss = loss.merge(s[CELL].drop_duplicates(), on=CELL)
    s["block"] = np.where(s["fold"] == "long", "long", "rolling")
    # pooled over folds, per seed; then seeds averaged
    per_seed = scores(s, ["block", "regime", "exp", "model", "plant", "seed"])
    per_plant = per_seed.groupby(["block", "regime", "exp", "model", "plant"]).agg(
        nrmse=("nrmse", "mean"), nrmse_sd=("nrmse", "std"), nmae=("nmae", "mean"), mbe=("mbe", "mean"),
        r2=("r2", "mean"), n=("n", "first")).reset_index()
    ref = per_plant[per_plant["model"] == "smart"].set_index(["block", "regime", "plant"])["nrmse"]
    if ref.empty:
        ref_all, _ = sums(["E1"]) if "E1" not in exps else (s, None)
        ref_all["block"] = np.where(ref_all["fold"] == "long", "long", "rolling")
        r = scores(ref_all[ref_all["model"] == "smart"], ["block", "regime", "plant", "seed"])
        ref = r.groupby(["block", "regime", "plant"])["nrmse"].mean()
    key = pd.MultiIndex.from_frame(per_plant[["block", "regime", "plant"]])
    per_plant["skill_sp"] = 1 - per_plant["nrmse"] / ref.reindex(key).to_numpy()
    flagged = set(config.load().get("qc_flagged", []))
    agg = dict(nrmse=("nrmse", "mean"), nmae=("nmae", "mean"), mbe=("mbe", "mean"), r2=("r2", "mean"),
               skill_sp=("skill_sp", "mean"), seed_sd=("nrmse_sd", "mean"), plants=("plant", "nunique"))
    keys = ["block", "regime", "exp", "model"]
    summary = pd.concat([
        per_plant.groupby(keys).agg(**agg).reset_index().assign(plant_set="all"),
        per_plant[~per_plant["plant"].isin(flagged)].groupby(keys).agg(**agg).reset_index().assign(plant_set="clean"),
    ], ignore_index=True)
    per_lead = scores(s[s["block"] == "rolling"], ["regime", "exp", "model", "lead"])
    tag = "_".join(exps)
    summary.sort_values(["plant_set", "block", "regime", "nrmse"]).to_csv(out / f"{tag}_summary.csv", index=False)
    per_plant.to_csv(out / f"{tag}_per_plant.csv", index=False)
    per_lead.to_csv(out / f"{tag}_per_lead.csv", index=False)
    main = summary[(summary["block"] == "rolling") & (summary["plant_set"] == "all")]
    dm_tables(loss[loss["fold"] != "long"], main).to_csv(
        out / f"{tag}_dm.csv", index=False)
    shap_table(exps, out, tag)
    print(main.sort_values(["regime", "nrmse"]).to_string(index=False))


def dm_tables(loss: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Each model against smart persistence, the best model of its regime and the proposed blend."""
    rows = []
    lag = {"id1h": 6, "id15": 6, "da": 2}
    loss = loss.groupby(["regime", "model", "plant", "issue"])["loss"].mean().reset_index()
    for regime, lr in loss.groupby("regime"):
        sm = summary[summary["regime"] == regime]
        best = sm.sort_values("nrmse")["model"].iloc[0] if len(sm) else None
        piv = lr.pivot_table(index=["plant", "issue"], columns="model", values="loss")
        for ref in dict.fromkeys(("smart", best, PROPOSED)):
            if ref not in piv.columns:
                continue
            for m in piv.columns:
                if m == ref:
                    continue
                for plant, p in piv.groupby(level="plant"):
                    d = p[[m, ref]].dropna()
                    r = stats.dm_test(d[m].to_numpy(), d[ref].to_numpy(), h=lag.get(regime, 1))
                    rows.append({"regime": regime, "model": m, "reference": ref, "plant": plant, **r})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = out.groupby(["regime", "reference"])["p"].transform(lambda p: stats.holm(p.to_numpy()))
    return out


def shap_table(exps, out: Path, tag: str):
    parts = []
    for e in exps:
        for f in config.results_dir(e).glob("*/*/*_shap.parquet"):
            c = pd.read_parquet(f).drop(columns="lead")
            parts.append(c.abs().mean().rename("mean_abs").to_frame().assign(regime=f.parent.parent.name,
                                                                              model=f.parent.name))
    if parts:
        t = pd.concat(parts).reset_index(names="feature")
        t = t.groupby(["regime", "model", "feature"])["mean_abs"].mean().reset_index()
        t.sort_values(["regime", "model", "mean_abs"], ascending=[True, True, False]).to_csv(
            out / f"{tag}_shap.csv", index=False)


def interval_tables(out: Path):
    """Raw and conformalised intervals per lead: quantile models get CQR, point models
    (LightGBM, the lead-wise blend) symmetric intervals from validation residuals."""
    rows = []
    sources = [("E7", None), ("E1", {"lgbm"}), ("E5", {"chronos2", "chronos2_ft"}),
               ("E9", {"blend_chronos", "blend_chronos_w60", "blend_q", "blend_qft", "blend_qft3",
                       "blend_q_w60", "blend_qft_w60"})]
    for exp, only in sources:
        for info in files(exp):
            if only and info["model"] not in only:
                continue
            df = pd.read_parquet(info["path"])
            val, test = df[df["split"] == "val"], df[df["split"] == "test"]
            val = val[val["y"].notna() & (val["sol_elev"] > 0)]
            tday = _day(test)
            meta = {k: v for k, v in info.items() if k != "path"}
            for alpha, (lo, hi) in LEVELS.items():
                variants = {}
                if lo in df.columns:
                    variants["raw"] = (tday[lo].to_numpy(), tday[hi].to_numpy())
                    if len(val):
                        variants["cqr"] = conformal.cqr(val[lo].to_numpy(), val[hi].to_numpy(), val["y"].to_numpy(),
                                                        tday[lo].to_numpy(), tday[hi].to_numpy(), alpha,
                                                        val["lead"].to_numpy(), tday["lead"].to_numpy())
                        variants["cqr_online"] = _online(test, val, lo, hi, alpha, tday.index)
                elif len(val):
                    variants["residual"] = conformal.residual_interval(
                        val["yhat"].to_numpy(), val["y"].to_numpy(), tday["yhat"].to_numpy(), alpha,
                        val["lead"].to_numpy(), tday["lead"].to_numpy())
                    variants["residual_online"] = _online(test, val, "yhat", "yhat", alpha, tday.index)
                for vname, (a, b) in variants.items():
                    a, b = np.clip(a, 0, None), np.clip(b, 0, None)
                    rows.append({**meta, "alpha": alpha, "method": vname,
                                 **metrics.interval(tday["y"].to_numpy(), a, b, alpha)})
            qcols = [c for c in df.columns if re.fullmatch(r"q[\d.]+", c)]
            if qcols:
                lv = [float(c[1:]) for c in qcols]
                rows.append({**meta, "alpha": np.nan, "method": "pinball",
                             "pinball": metrics.pinball(tday["y"].to_numpy(), tday[qcols].to_numpy(), lv)})
    t = pd.DataFrame(rows)
    t.to_csv(out / "E7_intervals_raw.csv", index=False)
    t = t[common_cells(t, "intervals")]
    by = ["regime", "exp", "model", "method", "alpha"]
    cols = ["picp", "pinaw", "winkler", "pinball"]
    t[t["fold"] == "long"].groupby(by, dropna=False)[cols].mean().reset_index().to_csv(
        out / "E7_intervals_long.csv", index=False)
    agg = t[t["fold"] != "long"].groupby(by, dropna=False)[cols].mean().reset_index()
    agg.to_csv(out / "E7_intervals.csv", index=False)
    print(agg.to_string(index=False))


def _online(test, val, lo, hi, alpha, keep):
    """CQR start from validation, then online tracking through the whole test block (night included)."""
    score = np.maximum(val[lo] - val["y"], val["y"] - val[hi]).to_numpy()
    q0 = conformal._qhat(score, alpha)
    t = test.sort_values("issue")
    step = (t["target"].diff().dropna().abs().min()) if len(t) > 1 else pd.Timedelta("1h")
    day = (t["sol_elev"] > 0).to_numpy()
    a, b = conformal.online(t[lo].to_numpy(), t[hi].to_numpy(), np.where(day, t["y"].to_numpy(), np.nan),
                            t["issue"].to_numpy(), (t["target"] + step).to_numpy(), alpha, q0,
                            groups=t["lead"].to_numpy())
    a, b = pd.Series(a, index=t.index), pd.Series(b, index=t.index)
    return a.reindex(keep).to_numpy(), b.reindex(keep).to_numpy()


def imputation_table(out: Path):
    parts = [pd.read_csv(f) for f in config.results_dir("E2").glob("*/impscore/*.csv")]
    if parts:
        t = pd.concat(parts)
        by_var = t.groupby(["imputer", "var"])["nmse"].mean().unstack(0)
        by_var.to_csv(out / "E2_impscore_by_var.csv")
        overall = t.groupby("imputer")["nmse"].agg(["mean", "median"])
        overall.to_csv(out / "E2_impscore.csv")
        print(overall.sort_values("mean").to_string())


def outage_table(out: Path):
    parts = [pd.read_csv(f).assign(regime=f.parent.parent.name)
             for f in config.results_dir("E2o").glob("*/impscore/*.csv")]
    if parts:
        t = pd.concat(parts)
        g = t.groupby(["regime", "scenario", "filler"])
        s = pd.DataFrame({"nmse_median": g["nmse"].median(), "filled": g["filled"].mean(),
                          "lost_share": g["lost_share"].mean()})
        s.to_csv(out / "E2o_impscore.csv")
        print(s.to_string())


def fs_tables(out: Path):
    rows = []
    for f in config.results_dir("E3").glob("*/rank/*.json"):
        method, plant, fold = f.stem.split("_")
        r = pd.Series(json.loads(f.read_text()))
        rows.append({"regime": f.parent.parent.name, "method": method, "plant": int(plant), "fold": fold,
                     "rank": list(r.index)})
    if not rows:
        return
    from pvf.features.selection import jaccard
    from scipy.stats import spearmanr
    t = pd.DataFrame(rows)
    stab = []
    for (regime, method, plant), g in t[t["fold"] != "long"].groupby(["regime", "method", "plant"]):
        for k in (10, 20, 40):
            tops = [r[:k] for r in g["rank"]]
            pair = [jaccard(a, b) for i, a in enumerate(tops) for b in tops[i + 1:]]
            stab.append({"regime": regime, "method": method, "plant": plant, "k": k,
                         "jaccard_folds": float(np.mean(pair)) if pair else np.nan})
    pd.DataFrame(stab).groupby(["regime", "method", "k"])["jaccard_folds"].mean().reset_index().to_csv(
        out / "E3_stability.csv", index=False)
    agree = []
    for (regime, plant, fold), g in t.groupby(["regime", "plant", "fold"]):
        ranks = {r.method: {f: i for i, f in enumerate(r.rank)} for r in g.itertuples()}
        ms = sorted(ranks)
        for i, a in enumerate(ms):
            for b in ms[i + 1:]:
                feats = sorted(set(ranks[a]) & set(ranks[b]))
                rho = spearmanr([ranks[a][f] for f in feats], [ranks[b][f] for f in feats]).statistic
                agree.append({"regime": regime, "pair": f"{a}-{b}", "plant": plant, "fold": fold, "spearman": rho})
    pd.DataFrame(agree).groupby(["regime", "pair"])["spearman"].mean().reset_index().to_csv(
        out / "E3_method_agreement.csv", index=False)


def main():
    exps = sys.argv[1:] or ["E1"]
    out = config.results_dir("report")
    out.mkdir(parents=True, exist_ok=True)
    point = [e for e in exps if e != "E7"]
    if point:
        point_tables(point, out)
    if "E7" in exps:
        interval_tables(out)
    if "E2" in exps:
        imputation_table(out)
    if "E2o" in exps:
        outage_table(out)
    if "E3" in exps:
        fs_tables(out)


if __name__ == "__main__":
    main()
