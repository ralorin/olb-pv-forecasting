"""Rows of the article's tables (LaTeX), from the CSV files of pvf.report.

    python -m pvf.tables          writes results/report/article/tab_*.tex

Needs the reports E1 E4 E5 E9, E7, E6, E8, E3 and E2. Bold marks the lowest
error of a column. DM columns count the plants where a model is worse than,
not different from and better than the proposed blend (Holm-adjusted p < 0.05).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pvf import config
from pvf.article import NAMES, OLB, REGIMES, SHORT, TAG

N = {**NAMES, "chronos2": "Chronos-2 (zero-shot)", "chronos2_ft": "Chronos-2 (LoRA)", OLB: r"\textbf{OLB (proposed)}",
     "blend_q_w60": "Quantile OLB (median)"}
GROUPS = [("Reference forecasts", ["persistence", "smart", "clim", "cliper"]),
          ("Per-plant tabular models", ["ridge", "knn", "svr", "mlp", "rf", "xgb", "lgbm"]),
          ("Per-plant sequence models", ["lstm", "cnnlstm"]),
          ("Global models", ["nhits", "tft", "patchtst", "chronos2", "chronos2_ft"]),
          ("Combination", [OLB])]
COMB = [(r"\textit{Same two parts, other weights}", None),
        ("Equal weights", "blend_chronos_eq"), ("Best single part per lead", "blend_chronos_sel"),
        ("Inverse MSE", "blend_chronos_inv"), ("Unconstrained least squares", "blend_chronos_ols"),
        ("Convex, fixed", "blend_chronos"), ("Convex, online, $W=30$", "blend_chronos_w30"),
        (r"\textbf{Convex, online, $W=60$ (OLB)}", OLB),
        (r"\textit{Other parts}", None),
        ("LightGBM on clear-sky index, fixed", "blend_kcs"), ("Chronos-2 LoRA, fixed", "blend_ft"),
        ("Chronos-2 LoRA, online", "blend_ft_w60"), ("Both Chronos-2 versions, fixed", "blend_ft3"),
        ("Satellite ConvLSTM instead of Chronos-2, fixed", "blend_sat"),
        ("Chronos-2 and satellite ConvLSTM, fixed", "blend_all"),
        ("LightGBM trained on all plants, online", "blend_pool_w60")]
QUANT = [("LightGBM quantile", "lgbm_q"), ("Chronos-2 (zero-shot)", "chronos2"), ("Chronos-2 (LoRA)", "chronos2_ft"),
         ("Quantile blend, fixed", "blend_q"), (r"\textbf{Quantile OLB}", "blend_q_w60")]
SAT = [("LightGBM, no satellite", "lgbm"), ("LightGBM + satellite features", "lgbm_sat"),
       ("CNN-LSTM, no satellite", "cnnlstm"), ("Satellite CNN-LSTM, no NWP", "sat_cnn"),
       ("Satellite ConvLSTM, no NWP", "sat_convlstm"), ("CNN-LSTM fusion, NWP + satellite CNN", "fusion_cnn"),
       ("CNN-LSTM fusion, NWP + satellite ConvLSTM", "fusion_convlstm")]
DONORS = [("Own plant", "lgbm"), ("All six plants", "lgbm@all"), ("The other five plants", "lgbm@lopo")]
IMPUTERS = [("Left missing", "none"), ("Training mean", "mean"), ("Linear in time", "interp"),
            ("Run issued 6 h earlier", "prevrun"), ("KNN, $k=10$", "knn"), ("Bidirectional LSTM", "lstm"),
            ("Best per variable", "adaptive"), ("LSTM or KNN by spectral entropy", "entropy")]
END = r" \\"
SPACE = r"\addlinespace"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(config.results_dir("report", name))


def num(x: float, bold: bool = False, d: int = 4) -> str:
    if not np.isfinite(x):
        return "--"
    s = f"{x:.{d}f}".replace("-", "$-$")
    return rf"\textbf{{{s}}}" if bold else s


def head(text: str, cols: int) -> str:
    return rf"\multicolumn{{{cols}}}{{l}}{{\textit{{{text}}}}}" + END


def write(name: str, lines: list[str]):
    out = config.results_dir("report", "article", f"tab_{name}.tex")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out)


class Points:
    """Point metrics and DM counts of one report."""

    def __init__(self, tag: str):
        s = read(f"{tag}_summary.csv")
        self.s = s[s["plant_set"] == "all"].set_index(["block", "regime", "model"])
        self.dm_table = read(f"{tag}_dm.csv")

    def __call__(self, block, regime, model, col="nrmse") -> float:
        try:
            return float(self.s.loc[(block, regime, model), col])
        except KeyError:
            return np.nan

    def dm(self, regime, model, ref=OLB) -> str:
        d = self.dm_table
        d = d[(d["regime"] == regime) & (d["model"] == model) & (d["reference"] == ref)]
        if d.empty:
            return "--"
        sig = d["p_holm"] < 0.05
        return f"{(sig & (d['dm'] > 0)).sum()}/{(~sig).sum()}/{(sig & (d['dm'] < 0)).sum()}"


def main_results(p: Points):
    models = [m for _, g in GROUPS for m in g]
    best = {(b, r): min((p(b, r, m), m) for m in models if np.isfinite(p(b, r, m)))[1]
            for b in ("rolling", "long") for r in REGIMES}
    rows, dm, extra = [], [], []
    for g, ms in GROUPS:
        rows.append(head(g, 10))
        extra.append(head(g, 13))
        for m in ms:
            c = [N[m]]
            for r in REGIMES:
                top = best["rolling", r] == m
                c += [num(p("rolling", r, m), top), "0" if m == "smart" else num(p("rolling", r, m, "skill_sp"), top, 3),
                      num(p("long", r, m), best["long", r] == m)]
            rows.append(" & ".join(c) + END)
            if m != OLB:
                dm.append(" & ".join([N[m]] + [p.dm(r, m) for r in REGIMES]) + END)
        for m in ms + (["blend_q_w60"] if OLB in ms else []):
            c = [N[m]]
            for r in REGIMES:
                c += [num(p("rolling", r, m, "nmae")), num(100 * p("rolling", r, m, "mbe"), d=2),
                      num(p("rolling", r, m, "r2"), d=3), num(p("long", r, m, "nmae"))]
            extra.append(" & ".join(c) + END)
        for t in (rows, dm, extra):
            t.append(SPACE)
    write("main", rows[:-1])
    write("dm", dm[:-2])
    write("extra", extra[:-1])


def combinations(p: Points):
    rows = []
    for name, m in COMB:
        if m is None:
            rows += [SPACE] * bool(rows) + [rf"\multicolumn{{10}}{{l}}{{{name}}}" + END]
            continue
        c = [name]
        for r in REGIMES:
            c += [num(p("rolling", r, m)), p.dm(r, m), num(p("long", r, m))]
        rows.append(" & ".join(c) + END)
    write("comb", rows)


def probabilistic(alpha: float = 0.1):
    roll, long = read("E7_intervals.csv"), read("E7_intervals_long.csv")

    def v(t, r, m, method, col):
        d = t[(t["regime"] == r) & (t["model"] == m) & (t["method"] == method)]
        d = d if method == "pinball" else d[np.isclose(d["alpha"], alpha)]
        return float(d[col].iloc[0]) if len(d) else np.nan

    rows = []
    for r in REGIMES:
        rows.append(head(SHORT[r], 8))
        t = {m: [v(roll, r, m, "pinball", "pinball"), v(long, r, m, "pinball", "pinball"), v(roll, r, m, "raw", "picp"),
                 v(roll, r, m, "cqr_online", "picp"), v(roll, r, m, "cqr_online", "pinaw"),
                 v(roll, r, m, "cqr_online", "winkler"), v(long, r, m, "cqr_online", "winkler")] for _, m in QUANT}
        low = np.min(list(t.values()), axis=0)
        for name, m in QUANT:
            c = [num(x, k in (0, 1, 5, 6) and np.isclose(x, low[k]), 4 if k < 2 else 3) for k, x in enumerate(t[m])]
            rows.append(" & ".join([name] + c) + END)
        rows.append(SPACE)
    write("prob", rows[:-1])


def per_plant():
    d = read(f"{TAG}_per_plant.csv")
    d = d[d["block"] == "rolling"].set_index(["regime", "model", "plant"])["nrmse"]
    rows = []
    for r in REGIMES:
        rows.append(head(SHORT[r], 8))
        t = {}
        for m in ("smart", "rf", "xgb", "lgbm", "chronos2", OLB):
            x = [float(d[r, m, p]) for p in config.load()["plants"]]
            t[m] = x + [np.mean(x)]
        low = np.min(list(t.values()), axis=0)
        rows += [" & ".join([N[m]] + [num(x, x == low[k]) for k, x in enumerate(v)]) + END for m, v in t.items()]
        rows.append(SPACE)
    write("plant", rows[:-1])


def ablations():
    e = {k: Points(k) for k in ("E6", "E8", "E3", "E2")}
    rows = [head("Satellite irradiance as an input", 4)]
    rows += [" & ".join([n] + [num(e["E6"]("rolling", r, m)) for r in ("id15", "id1h")] + ["--"]) + END for n, m in SAT]
    rows += [SPACE, head("Training data of LightGBM (one seed)", 4)]
    rows += [" & ".join([n, "--"] + [num(e["E8"]("rolling", r, m)) for r in ("id1h", "da")]) + END for n, m in DONORS]
    write("sat_transfer", rows)
    rows = [" & ".join([n] + [num(e["E3"]("rolling", r, f"lgbm@{m}{k}")) for r in ("id1h", "da") for k in (10, 20, 40)])
            + END for n, m in (("Boosting gain", "gain"), ("Mutual information", "mi"), ("Permutation", "perm"))]
    every = [rf"\multicolumn{{3}}{{c}}{{{num(e['E3']('rolling', r, 'lgbm@all'))}}}" for r in ("id1h", "da")]
    write("fs", rows + [" & ".join(["All 146 inputs"] + every) + END])
    s = read("E2_impscore.csv").set_index("imputer")["median"]
    write("imp", [" & ".join([n, num(s.get(m, np.nan), d=2)] + [num(e["E2"]("rolling", r, f"{b}@{m}"))
                              for r in ("id1h", "da") for b in ("lgbm", "ridge", "mlp")]) + END for n, m in IMPUTERS])


def main():
    p = Points(TAG)
    main_results(p)
    combinations(p)
    probabilistic()
    per_plant()
    ablations()


if __name__ == "__main__":
    main()
