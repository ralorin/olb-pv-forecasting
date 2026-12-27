"""Figures from the report tables (and, for the QC figure, the raw PV).

    python -m pvf.figures qc                       timestamp check, needs only PV
    python -m pvf.figures lead skill shap --tag E1_E4_E5
    python -m pvf.figures intervals imputation
    python -m pvf.figures outages --tag E1_E2o
    python -m pvf.figures modality --tag E6         reads smart persistence from E1
    python -m pvf.figures blend --tag E1_E4_E5_E9   also reads results/E9/*/*/weights.csv
    python -m pvf.figures drift                     daily weights of the main online blend

PDF and PNG go to results/report/fig/.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from pvf import config

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
# colour follows the model, whatever subset a figure shows
HEADLINE = ["lgbm", "xgb", "cnnlstm", "tft", "chronos2", "nhits", "ridge", "chronos2_ft"]
# models outside the headline set stay grey and differ by dash pattern and marker
OTHER = {"rf": ("#4d4d4d", "-.", "v"), "svr": ("#9a9a9a", ":", "*"), "knn": ("#4d4d4d", ":", "h"),
         "mlp": ("#9a9a9a", "-.", "p"), "lstm": ("#4d4d4d", (0, (5, 1.5)), "<"),
         "patchtst": ("#9a9a9a", (0, (5, 1.5)), ">"), "lgbm_sat": ("#4d4d4d", (0, (1, 1)), "d"),
         "lgbm_kcs": ("#4d4d4d", (0, (3, 1, 1, 1)), "H")}
# E9 blends in ink, told apart by dash pattern and marker
OTHER.update({"blend_all": (INK, (0, (6, 1.5)), "*"), "blend_chronos": (INK, "-.", "x"), "blend_sat": (INK, (0, (1, 1)), "d"),
              "blend_q": (INK, (0, (3, 1, 1, 1)), "P"),
              "blend_kcs": (INK, (0, (5, 1.5)), "h"), "blend_ft": (INK, (0, (2, 1)), "X"),
              "blend_ft3": (INK, (0, (4, 1, 1, 1, 1, 1)), "8"), "blend_qft": (INK, (0, (1, 2)), "p"),
              "blend_qft3": (INK, (0, (6, 2)), "<"), "blend_chronos_w60": (INK, "-", "o"),
              "blend_chronos_w30": (INK, (0, (1, 1)), "s"), "blend_ft_w60": (INK, (0, (3, 1)), "D"),
              "blend_q_w60": (INK, (0, (5, 1)), "^"), "blend_qft_w60": (INK, (0, (2, 2)), "v")})
REF = "smart"
BASELINES = {"persistence", "smart", "clim", "cliper"}
REGIME_NAME = {"id1h": "Intra-day, 1 h", "id15": "Intra-day, 15 min", "da": "Day-ahead"}


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.5, "lines.markersize": 4.5, "legend.frameon": False, "pdf.fonttype": 42,
        "savefig.dpi": 300, "savefig.bbox": "tight", "axes.axisbelow": True,
    })


def style_of(model: str, i: int = 0) -> dict:
    if model == REF:
        return {"color": INK2, "marker": "", "linestyle": "--"}
    if model in HEADLINE:
        k = HEADLINE.index(model)
        return {"color": SLOTS[k], "marker": MARKERS[k], "linestyle": "-"}
    if model in OTHER:
        c, ls, mk = OTHER[model]
        return {"color": c, "marker": mk, "linestyle": ls}
    return {"color": "#4d4d4d", "marker": MARKERS[(i + 3) % len(MARKERS)], "linestyle": ":"}


def _out(fig, name: str):
    d = config.results_dir("report", "fig")
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(d / f"{name}.{ext}")
    print("wrote", d / f"{name}.pdf")


def _dates(ax):
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(minticks=3, maxticks=5)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def _heat(ax, t: pd.DataFrame, cmap, norm=None, fmt="{:.2f}"):
    """Cells with a thin surface gap and the value written in each one."""
    v = t.to_numpy(float)
    m = ax.pcolormesh(v, cmap=cmap, norm=norm, edgecolors="white", linewidth=1.5)
    ax.set_xlim(0, v.shape[1])
    ax.set_ylim(v.shape[0], 0)
    rgba = m.cmap(m.norm(v))
    for (i, j), x in np.ndenumerate(v):
        if np.isfinite(x):
            dark = 0.299 * rgba[i, j, 0] + 0.587 * rgba[i, j, 1] + 0.114 * rgba[i, j, 2] < 0.5
            ax.text(j + 0.5, i + 0.5, fmt.format(x), ha="center", va="center", fontsize=6.5,
                    color="white" if dark else INK)
    ax.set_xticks(np.arange(v.shape[1]) + 0.5, t.columns)
    ax.set_yticks(np.arange(v.shape[0]) + 0.5, t.index)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return m


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(config.results_dir("report", name))


def qc(names: dict | None = None):
    """Production centroid minus solar noon per day, as logged and after the DST fix."""
    import matplotlib.pyplot as plt
    from pvf.data import pvoutput, targets
    meta = targets.metadata()
    plants = config.load()["plants"]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.8), sharey=True)
    for ax, plant in zip(axes.ravel(), plants):
        lat, lon = meta[str(plant)]["coords"]
        raw = pvoutput.read(plant)["avg_power"]
        fixed, _ = targets.fixed_offset_days(raw.index, raw, lon)
        for label, days, kw in (("as logged", set(), {"color": "#b3b3b3", "s": 3, "linewidths": 0}),
                                ("corrected", fixed, None)):
            s = raw.copy()
            s.index = targets.to_utc(raw.index, days)
            s = s[s.index.notna()]
            off = targets.daily_offsets(s, pd.Index(s.index.tz_convert("Europe/Madrid").date).to_numpy(), lon)
            if kw:
                ax.scatter(off.index, off["off"], label=label, **kw)
            else:
                ax.plot(off["off"].rolling(15, center=True, min_periods=5).median(), color=SLOTS[0], label=label)
        for sw in targets.dst_switches(raw.index.min(), raw.index.max()):
            ax.axvline(sw, color=GRID, linewidth=0.8, zorder=0)
        ax.set_title((names or {}).get(plant, str(plant)), loc="left")
        ax.set_ylim(-150, 150)
        _dates(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Centroid - solar noon (min)")
    axes[0, 0].legend(loc="lower left", markerscale=3)
    fig.tight_layout()
    _out(fig, "qc_timestamps")


MAIN_BLEND = "blend_chronos_w60"   # lgbm + zero-shot Chronos-2, online weights; the other E9 blends are ablations
MAIN_QBLEND = "blend_q_w60"        # its quantile counterpart
VARIANTS = {"lgbm_kcs", "lgbm_sat"}   # input or target variants of lgbm, left out of the lead figure


def lead(tag: str, n: int = 4):
    """nRMSE by lead for the main blend and the n best single models of each regime,
    smart persistence as reference."""
    import matplotlib.pyplot as plt
    pl, sm = _table(f"{tag}_per_lead.csv"), _table(f"{tag}_summary.csv")
    sm = sm[(sm["block"] == "rolling") & (sm["plant_set"] == "all")]
    regimes = [r for r in REGIME_NAME if r in pl["regime"].unique()]
    fig, axes = plt.subplots(1, len(regimes), figsize=(2.5 * len(regimes), 2.4), squeeze=False)
    for ax, r in zip(axes[0], regimes):
        cand = sm[(sm["regime"] == r) & ~sm["model"].isin(BASELINES | VARIANTS)]
        best = cand[~cand["model"].str.startswith("blend_")].nsmallest(n, "nrmse")["model"].tolist()
        if (cand["model"] == MAIN_BLEND).any():
            best = [MAIN_BLEND] + best
        for i, m in enumerate(best + [REF]):
            d = pl[(pl["regime"] == r) & (pl["model"] == m)].sort_values("lead")
            if d.empty:
                continue
            x = d["lead"] * 0.25 if r == "id15" else (d["lead"] - 1 if r == "da" else d["lead"])
            ax.plot(x, d["nrmse"], label=m, markevery=max(1, len(d) // 6), **style_of(m, i))
        ax.set_title(REGIME_NAME[r], loc="left")
        ax.set_xlabel("Lead (h)" if r != "da" else "Hour of D+1 (UTC)")
        if r == "da":
            ax.set_xticks(range(0, 24, 3))
        ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("nRMSE (daytime)")
    handles, labels = {}, {}
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    ncol = min(7, len(handles))
    rows = -(-len(handles) // ncol)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=ncol,
               bbox_to_anchor=(0.5, -0.02 - 0.07 * rows))
    fig.tight_layout()
    _out(fig, f"lead_{tag}")


# E6: hue is the model family, line style and marker the inputs
MODALITY = {"lgbm": (0, "PV+NWP"), "lgbm_sat": (0, "PV+NWP+sat"), "cnnlstm": (2, "PV+NWP"),
            "sat_convlstm": (2, "PV+sat"), "fusion_convlstm": (2, "PV+NWP+sat")}
INPUTS = {"PV+NWP": ("-", "o"), "PV+sat": (":", "^"), "PV+NWP+sat": ("-.", "s")}


def modality(tag: str = "E6"):
    """nRMSE by lead for each input set, smart persistence (from E1) as reference."""
    import matplotlib.pyplot as plt
    pl = _table(f"{tag}_per_lead.csv")
    ref = _table("E1_per_lead.csv")
    ref = ref[ref["model"] == REF]
    regimes = [r for r in ("id15", "id1h") if r in pl["regime"].unique()]
    fig, axes = plt.subplots(1, len(regimes), figsize=(3.4 * len(regimes), 2.5), squeeze=False)
    for ax, r in zip(axes[0], regimes):
        for m, (slot, inputs) in MODALITY.items():
            d = pl[(pl["regime"] == r) & (pl["model"] == m)].sort_values("lead")
            if d.empty:
                continue
            ls, mk = INPUTS[inputs]
            x = d["lead"] * 0.25 if r == "id15" else d["lead"]
            ax.plot(x, d["nrmse"], color=SLOTS[slot], linestyle=ls, marker=mk,
                    markevery=max(1, len(d) // 6), label=f"{m} ({inputs})")
        d = ref[ref["regime"] == r].sort_values("lead")
        x = d["lead"] * 0.25 if r == "id15" else d["lead"]
        ax.plot(x, d["nrmse"], label="smart persistence", **style_of(REF))
        ax.set_title(REGIME_NAME[r], loc="left")
        ax.set_xlabel("Lead (h)")
        ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("nRMSE (daytime)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    _out(fig, f"modality_{tag}")


PARTS = {"E1/lgbm": "lgbm", "E5/chronos2": "chronos2", "E6/sat_convlstm": "sat_convlstm"}


def _lead_x(d: pd.DataFrame, r: str):
    return d["lead"] * 0.25 if r == "id15" else (d["lead"] - 1 if r == "da" else d["lead"])


def blend(tag: str = "E1_E4_E5_E9"):
    """E9: nRMSE by lead of the blends and their parts (top), mean weights by lead (bottom)."""
    import matplotlib.pyplot as plt
    pl = _table(f"{tag}_per_lead.csv")
    if "E6" not in tag.split("_"):     # the satellite part has its own report
        e6 = _table("E6_per_lead.csv")
        pl = pd.concat([pl, e6[e6["model"] == "sat_convlstm"]], ignore_index=True)
    regimes = [r for r in REGIME_NAME if r in pl[pl["exp"] == "E9"]["regime"].unique()]
    fig, axes = plt.subplots(2, len(regimes), figsize=(2.6 * len(regimes), 4.0), squeeze=False,
                             gridspec_kw={"height_ratios": [1.6, 1]}, sharex="col")
    for k, r in enumerate(regimes):
        top, bot = axes[0, k], axes[1, k]
        names = [b for b in ("blend_all", MAIN_BLEND) if
                 not pl[(pl["regime"] == r) & (pl["model"] == b)].empty]
        for m in list(PARTS.values()) + names + [REF]:
            d = pl[(pl["regime"] == r) & (pl["model"] == m)].sort_values("lead")
            if d.empty:
                continue
            s = ({"color": SLOTS[2], "linestyle": ":", "marker": "^"} if m == "sat_convlstm" else style_of(m))
            top.plot(_lead_x(d, r), d["nrmse"], label=m, markevery=max(1, len(d) // 6), **s)
        top.set_title(REGIME_NAME[r], loc="left")
        top.set_ylim(bottom=0)
        w = pd.read_csv(config.results_dir("E9", r, names[0], "weights.csv"))
        w = w[w["fold"] != "long"].groupby("lead").mean(numeric_only=True).reset_index()
        for c, m in PARTS.items():
            if c in w:
                s = ({"color": SLOTS[2], "linestyle": ":", "marker": "^"} if m == "sat_convlstm" else style_of(m))
                bot.plot(_lead_x(w, r), w[c], markevery=max(1, len(w) // 6), **s)
        bot.set_ylim(0, 1)
        bot.set_xlabel("Lead (h)" if r != "da" else "Hour of D+1 (UTC)")
        bot.set_title(f"Weights in {names[0]}", loc="left", fontsize=7, color=INK2)
        if r == "da":
            bot.set_xticks(range(0, 24, 6))
    axes[0, 0].set_ylabel("nRMSE (daytime)")
    axes[1, 0].set_ylabel("Weight")
    handles = {}
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    _out(fig, f"blend_{tag}")


def drift(model: str = MAIN_BLEND, part: str = "E5/chronos2"):
    """Daily weight of one part in an online blend: mean and range over leads, rolling folds
    against the long block. Faint rules mark where a rolling fold starts."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    regimes = [r for r in REGIME_NAME if config.results_dir("E9", r, model, "weights.csv").exists()]
    fig, axes = plt.subplots(1, len(regimes), figsize=(2.6 * len(regimes), 2.3), squeeze=False, sharey=True)
    colour = SLOTS[HEADLINE.index(part.split("/")[1])] if part.split("/")[1] in HEADLINE else INK
    for ax, r in zip(axes[0], regimes):
        w = pd.read_csv(config.results_dir("E9", r, model, "weights.csv"), parse_dates=["day"])
        w["day"] = w["day"].dt.tz_localize(None)
        roll = w[w["fold"] != "long"]
        for start in roll.groupby("fold")["day"].min().iloc[1:]:
            ax.axvline(start, color=GRID, linewidth=0.8, zorder=0)
        g = roll.groupby("day")[part].agg(["mean", "min", "max"])
        ax.fill_between(g.index, g["min"], g["max"], color=colour, alpha=0.18, linewidth=0,
                        label="range over leads")
        ax.plot(g.index, g["mean"], color=colour, linewidth=1.5, label="rolling folds, mean over leads")
        p = w[w["fold"] == "long"].groupby("day")[part].mean()
        ax.plot(p.index, p.values, color=INK, linestyle="--", linewidth=1.2, label="long block, mean over leads")
        ax.set_title(REGIME_NAME[r], loc="left")
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 5, 9)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axes[0, 0].set_ylabel(f"Weight of {part.split('/')[1]}")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    _out(fig, f"drift_{model}")


def skill(tag: str, regime: str = "id1h", n: int = 8):
    """Skill over smart persistence per plant and model (diverging, zero is grey)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    pp, sm = _table(f"{tag}_per_plant.csv"), _table(f"{tag}_summary.csv")
    pp = pp[(pp["block"] == "rolling") & (pp["regime"] == regime) & (pp["model"] != REF)]
    cand = sm[(sm["block"] == "rolling") & (sm["plant_set"] == "all") & (sm["regime"] == regime)
              & ~sm["model"].isin({REF} | VARIANTS)]
    cand = cand[~cand["model"].str.startswith("blend_") | (cand["model"] == MAIN_BLEND)]
    order = cand.nsmallest(n, "nrmse")["model"].tolist()
    t = pp.pivot_table(index="model", columns="plant", values="skill_sp").reindex(order)
    cmap = LinearSegmentedColormap.from_list("div", [SLOTS[1], "#ededed", SLOTS[0]])
    lim = max(0.05, float(np.nanmax(np.abs(t.to_numpy()))))
    fig, ax = plt.subplots(figsize=(0.55 * t.shape[1] + 1.6, 0.28 * t.shape[0] + 0.9))
    im = _heat(ax, t, cmap, TwoSlopeNorm(0, -lim, lim))
    ax.set_xlabel("Plant")
    ax.set_title(f"Skill over smart persistence, {REGIME_NAME.get(regime, regime)}", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    _out(fig, f"skill_{tag}_{regime}")


def shap(tag: str, model: str = "lgbm", k: int = 15):
    """Mean absolute TreeSHAP attribution, top features per regime."""
    import matplotlib.pyplot as plt
    t = _table(f"{tag}_shap.csv")
    t = t[t["model"] == model]
    regimes = [r for r in REGIME_NAME if r in t["regime"].unique()]
    fig, axes = plt.subplots(1, len(regimes), figsize=(2.6 * len(regimes), 0.16 * k + 0.8), squeeze=False)
    for ax, r in zip(axes[0], regimes):
        d = t[t["regime"] == r].nlargest(k, "mean_abs").iloc[::-1]
        ax.barh(d["feature"], d["mean_abs"], color=SLOTS[0], height=0.7)
        ax.set_title(REGIME_NAME[r], loc="left")
        ax.set_xlabel("Mean |SHAP|")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _out(fig, f"shap_{tag}_{model}")


# interval rows, top to bottom: (model, method, label); colour by model family, marker by calibration
INTERVALS = [("lgbm_q", "raw", "LightGBM quantile, raw"), ("lgbm_q", "cqr", "LightGBM quantile, CQR"),
             ("lgbm_q", "cqr_online", "LightGBM quantile, CQR online"),
             ("chronos2", "raw", "Chronos-2, raw"), ("chronos2", "cqr", "Chronos-2, CQR"),
             ("chronos2", "cqr_online", "Chronos-2, CQR online"),
             (MAIN_QBLEND, "raw", "Quantile blend, raw"), (MAIN_QBLEND, "cqr", "Quantile blend, CQR"),
             (MAIN_QBLEND, "cqr_online", "Quantile blend, CQR online"),
             ("lgbm", "residual", "LightGBM, residual"), ("lgbm", "residual_online", "LightGBM, residual online"),
             (MAIN_BLEND, "residual", "Point blend, residual"),
             (MAIN_BLEND, "residual_online", "Point blend, residual online")]
CALIB = {"raw": "o", "cqr": "s", "residual": "s", "cqr_online": "D", "residual_online": "D"}


def intervals(alpha: float = 0.1):
    """Coverage and Winkler score of the (1 - alpha) interval for each model and calibration."""
    import matplotlib.pyplot as plt
    t = _table("E7_intervals.csv")
    t = t[np.isclose(t["alpha"], alpha)]
    regimes = [r for r in REGIME_NAME if r in t["regime"].unique()]
    have = set(zip(t["model"], t["method"]))
    rows = [x for x in INTERVALS if (x[0], x[1]) in have]
    colour = {"lgbm_q": SLOTS[0], "lgbm": SLOTS[0], "chronos2": SLOTS[4], MAIN_QBLEND: INK, MAIN_BLEND: INK}
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(2, len(regimes), figsize=(2.3 * len(regimes) + 1.6, 0.26 * len(rows) * 2 + 1.0),
                             squeeze=False, sharey=True)
    for j, r in enumerate(regimes):
        d = t[t["regime"] == r].set_index(["model", "method"])
        for i, stat in enumerate(("picp", "winkler")):
            ax = axes[i, j]
            for k, (model, method, _) in enumerate(rows):
                v = d.loc[(model, method), stat]
                ax.plot(v, y[k], linestyle="", marker=CALIB[method], color=colour[model],
                        markerfacecolor="white" if method == "raw" else colour[model], markersize=5)
            if stat == "picp":
                ax.axvline(1 - alpha, color=INK2, linestyle="--", linewidth=1)
                ax.set_xlim(right=max(ax.get_xlim()[1], 1 - alpha + 0.01))
                ax.set_title(REGIME_NAME[r], loc="left")
            ax.set_xlabel(f"Coverage (nominal {1 - alpha:.2f})" if stat == "picp" else "Winkler (lower is better)")
            ax.grid(axis="y", visible=False)
            for k in range(1, len(rows)):   # thin rules between models
                if rows[k][0] != rows[k - 1][0]:
                    ax.axhline(y[k] + 0.5, color=GRID, linewidth=0.8)
    axes[0, 0].set_yticks(y, [x[2] for x in rows])
    fig.tight_layout()
    _out(fig, "intervals")


def imputation():
    """Reconstruction error on simulated gaps, per variable and imputer (lower is better)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    t = pd.read_csv(config.results_dir("report", "E2_impscore_by_var.csv"), index_col=0)
    t = t[t.mean().sort_values().index]
    cmap = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#257de0", "#0e3d7e"])
    t.index = [c.replace("nwp_", "") for c in t.index]
    fig, ax = plt.subplots(figsize=(0.7 * t.shape[1] + 1.8, 0.2 * t.shape[0] + 0.9))
    im = _heat(ax, t, cmap)
    ax.tick_params(axis="y", labelsize=6)
    ax.set_title("Normalised MSE on simulated gaps", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    _out(fig, "imputation")


FILLERS = {"none": "none (LightGBM native)", "prevrun": "older run", "lag24": "same hour, day before",
           "mean": "mean", "knn": "KNN", "prevrun_knn": "older run + KNN"}
SCEN_NAME = {"runs10": "10% of runs\nlost", "runs30": "30% of runs\nlost", "vars30": "30% of runs lose\n1/4 of variables"}


def outages(tag: str = "E1_E2o"):
    """nRMSE under simulated NWP outages per filler, with the clean model as reference."""
    import matplotlib.pyplot as plt
    sm = _table(f"{tag}_summary.csv")
    sm = sm[(sm["block"] == "rolling") & (sm["plant_set"] == "all")]
    t = sm[sm["exp"] == "E2o"].copy()
    t[["filler", "scenario"]] = t["model"].str.split("@").str[1].str.split("+", expand=True)
    regimes = [r for r in REGIME_NAME if r in t["regime"].unique()]
    fillers = [f for f in FILLERS if f in t["filler"].unique()]
    scens = [c for c in SCEN_NAME if c in t["scenario"].unique()]
    fig, axes = plt.subplots(1, len(regimes), figsize=(3.3 * len(regimes), 2.6), squeeze=False, sharey=True)
    off = np.linspace(-0.3, 0.3, len(fillers))
    for ax, r in zip(axes[0], regimes):
        clean = sm[(sm["exp"] == "E1") & (sm["regime"] == r) & (sm["model"] == "lgbm")]["nrmse"]
        ref = sm[(sm["exp"] == "E1") & (sm["regime"] == r) & (sm["model"] == REF)]["nrmse"]
        if len(clean):
            ax.axhline(clean.iloc[0], color=INK, linewidth=1, label="no outage")
        if len(ref):
            ax.axhline(ref.iloc[0], color=INK2, linestyle="--", linewidth=1, label="smart persistence")
        for i, f in enumerate(fillers):
            d = t[(t["regime"] == r) & (t["filler"] == f)].set_index("scenario").reindex(scens)
            ax.plot(np.arange(len(scens)) + off[i], d["nrmse"], linestyle="", marker=MARKERS[i],
                    markersize=5, color=SLOTS[i], markeredgecolor="white", markeredgewidth=0.6, label=FILLERS[f])
        ax.set_xticks(range(len(scens)), [SCEN_NAME[c] for c in scens])
        ax.set_xlim(-0.5, len(scens) - 0.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(REGIME_NAME[r], loc="left")
    axes[0, 0].set_ylabel("nRMSE (daytime)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    _out(fig, "outages")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["qc", "lead", "skill", "shap", "intervals", "imputation", "outages",
                                                "modality", "blend", "drift"])
    ap.add_argument("--tag", default="E1")
    ap.add_argument("--regime", default="id1h")
    a = ap.parse_args()
    _style()
    for w in a.what:
        if w in ("lead", "shap", "outages", "modality", "blend"):
            globals()[w](a.tag)
        elif w == "skill":
            skill(a.tag, a.regime)
        else:
            globals()[w]()


if __name__ == "__main__":
    main()
