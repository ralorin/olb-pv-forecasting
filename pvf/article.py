"""Figures of the article, with the names used in the text.

    python -m pvf.article [components drift skill intervals outages qc lead]

Reads the tables of pvf.report and pvf.analysis; output in results/report/article/.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from pvf import config
from pvf import figures as F

TAG = "E1_E4_E5_E9"
OLB, FIXED = "blend_chronos_w60", "blend_chronos"
NAMES = {"persistence": "Persistence", "smart": "Smart persistence", "clim": "Climatology", "cliper": "CLIPER",
         "ridge": "Ridge", "knn": "kNN", "svr": "SVR", "mlp": "MLP", "rf": "Random forest", "xgb": "XGBoost",
         "lgbm": "LightGBM", "lstm": "LSTM", "cnnlstm": "CNN-LSTM", "nhits": "NHITS", "tft": "TFT",
         "patchtst": "PatchTST", "chronos2": "Chronos-2", "chronos2_ft": "Chronos-2 LoRA", OLB: "OLB (proposed)",
         FIXED: "Fixed weights"}
SHORT = {**F.REGIME_NAME, "id15": "Intra-day, 15 min", "id1h": "Intra-day, 1 h", "da": "Day-ahead"}
REGIMES = ["id15", "id1h", "da"]


def plant_names() -> dict[int, str]:
    return {p: f"P{i}" for i, p in enumerate(config.load()["plants"], 1)}


def _out(fig, name: str):
    d = config.results_dir("report", "article")
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(d / f"{name}.{ext}")
    print("wrote", d / f"{name}.pdf")


def _legend(fig, axes, ncol, y):
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y))


def _xaxis(ax, r):
    ax.set_xlabel("Hour of day D+1 (UTC)" if r == "da" else "Lead time (h)")
    if r == "da":
        ax.set_xticks(range(0, 24, 6))
    elif r == "id1h":
        ax.set_xticks(range(1, 7))
    else:
        ax.set_xticks(range(0, 7))


def components():
    """nRMSE by lead of the two parts and the blend, and the mean weight of Chronos-2."""
    import matplotlib.pyplot as plt
    pl = F._table(f"{TAG}_per_lead.csv")
    w = pd.read_csv(config.results_dir("report", "analysis", "weights.csv"))
    w = w[w["block"] == "rolling"]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.0), gridspec_kw={"height_ratios": [1.6, 1]}, sharex="col",
                             sharey="row")
    c2 = F.style_of("chronos2")["color"]
    for k, r in enumerate(REGIMES):
        top, bot = axes[0, k], axes[1, k]
        for m in ("smart", "lgbm", "chronos2", OLB):
            d = pl[(pl["regime"] == r) & (pl["model"] == m)].sort_values("lead")
            top.plot(F._lead_x(d, r), d["nrmse"], label=NAMES[m], markevery=max(1, len(d) // 6), **F.style_of(m))
        top.set_title(SHORT[r], loc="left")
        for kind, ls in (("fixed", "--"), ("online", "-")):
            d = w[(w["regime"] == r) & (w["kind"] == kind)].sort_values("lead")
            bot.plot(F._lead_x(d, r), d["mean"], color=c2, linestyle=ls, label=f"{kind} weights")
        bot.set_ylim(0, 1)
        _xaxis(bot, r)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("nRMSE")
    axes[1, 0].set_ylabel("Weight of Chronos-2")
    axes[1, 2].legend(loc="upper right")
    _legend(fig, axes[0], 4, -0.05)
    fig.tight_layout()
    _out(fig, "components")


def drift():
    """Daily weight of Chronos-2 in the online blend."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    part, colour = "E5/chronos2", F.style_of("chronos2")["color"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.3), sharey=True)
    for ax, r in zip(axes, REGIMES):
        w = pd.read_csv(config.results_dir("E9", r, OLB, "weights.csv"), parse_dates=["day"])
        w["day"] = w["day"].dt.tz_localize(None)
        roll = w[w["fold"] != "long"]
        for start in roll.groupby("fold")["day"].min().iloc[1:]:
            ax.axvline(start, color=F.GRID, linewidth=0.8, zorder=0)
        g = roll.groupby("day")[part].agg(["mean", "min", "max"])
        ax.fill_between(g.index, g["min"], g["max"], color=colour, alpha=0.18, linewidth=0, label="range over leads")
        ax.plot(g.index, g["mean"], color=colour, label="rolling folds, mean over leads")
        p = w[w["fold"] == "long"].groupby("day")[part].mean()
        ax.plot(p.index, p.values, color=F.INK, linestyle="--", linewidth=1.2, label="long block, mean over leads")
        ax.set_title(SHORT[r], loc="left")
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 5, 9)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axes[0].set_ylabel("Weight of Chronos-2")
    _legend(fig, axes[:1], 3, -0.1)
    fig.tight_layout()
    _out(fig, "drift")


def skill(n: int = 6):
    """Skill over smart persistence per plant: the blend and the n best single models."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    pp, sm = F._table(f"{TAG}_per_plant.csv"), F._table(f"{TAG}_summary.csv")
    pp = pp[pp["block"] == "rolling"].assign(plant=lambda d: d["plant"].map(plant_names()))
    sm = sm[(sm["block"] == "rolling") & (sm["plant_set"] == "all")]
    tables = []
    for r in REGIMES:
        c = sm[(sm["regime"] == r) & ~sm["model"].str.startswith("blend_") & ~sm["model"].isin(F.BASELINES | F.VARIANTS)]
        order = [OLB] + c.nsmallest(n, "nrmse")["model"].tolist()
        t = pp[pp["regime"] == r].pivot_table(index="model", columns="plant", values="skill_sp").reindex(order)
        tables.append(t.rename(index=NAMES))
    v = np.concatenate([t.to_numpy().ravel() for t in tables])
    cmap = LinearSegmentedColormap.from_list("seq", ["#eef5fe", F.SLOTS[0]])
    norm = plt.Normalize(max(0, np.nanmin(v)), np.nanmax(v))
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 0.27 * (n + 1) + 0.6))
    for ax, r, t in zip(axes, REGIMES, tables):
        F._heat(ax, t, cmap, norm)
        ax.set_title(SHORT[r], loc="left")
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=1.0)
    _out(fig, "skill")


def lead(n: int = 5):
    """nRMSE by lead of the blend and the n best single models of each regime."""
    import matplotlib.pyplot as plt
    pl, sm = F._table(f"{TAG}_per_lead.csv"), F._table(f"{TAG}_summary.csv")
    sm = sm[(sm["block"] == "rolling") & (sm["plant_set"] == "all")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    for ax, r in zip(axes, REGIMES):
        c = sm[(sm["regime"] == r) & ~sm["model"].str.startswith("blend_") & ~sm["model"].isin(F.BASELINES | F.VARIANTS)]
        for m in ["smart"] + c.nsmallest(n, "nrmse")["model"].tolist() + [OLB]:
            d = pl[(pl["regime"] == r) & (pl["model"] == m)].sort_values("lead")
            ax.plot(F._lead_x(d, r), d["nrmse"], label=NAMES[m], markevery=max(1, len(d) // 6), **F.style_of(m))
        ax.set_title(SHORT[r], loc="left")
        _xaxis(ax, r)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("nRMSE")
    _legend(fig, axes, 5, -0.14)
    fig.tight_layout()
    _out(fig, "lead")


def renamed():
    """Figures of pvf.figures whose only change is the label of the proposed method."""
    F._out = _out
    F.REGIME_NAME = {r: SHORT[r] for r in REGIMES}
    F.INTERVALS = [(m, k, l.replace("Quantile blend", "Quantile OLB").replace("Point blend", "OLB"))
                   for m, k, l in F.INTERVALS]


def main():
    todo = sys.argv[1:] or ["components", "drift", "skill", "intervals", "outages", "qc", "lead"]
    F._style()
    renamed()
    for w in todo:
        if w == "qc":
            F.qc(plant_names())
        elif w in ("intervals", "outages"):
            getattr(F, w)()
        else:
            globals()[w]()


if __name__ == "__main__":
    main()
