from __future__ import annotations

from pvf.models import baselines, deep, tabular
from pvf.models.panel import NF, Chronos2

BUILD = {
    "persistence": baselines.Persistence,
    "smart": baselines.SmartPersistence,
    "clim": baselines.Climatology,
    "cliper": baselines.Cliper,
    "ridge": lambda: tabular.Sk("ridge"),
    "knn": lambda: tabular.Sk("knn"),
    "svr": lambda: tabular.Sk("svr", max_rows=20000),
    "mlp": lambda: tabular.Sk("mlp"),
    "rf": lambda: tabular.Sk("rf"),
    "lgbm": tabular.LGBM,
    "lgbm_sat": tabular.LGBM,
    "lgbm_q": lambda: tabular.LGBM(quantiles=True),
    "lgbm_kcs": lambda: tabular.LGBM(target="kcs"),
    "xgb": tabular.XGB,
    "lstm": lambda: deep.Seq(conv=False),
    "cnnlstm": lambda: deep.Seq(conv=True),
    "sat_cnn": lambda: deep.Seq(conv=True, variant="sat"),
    "fusion_cnn": lambda: deep.Seq(conv=True, variant="fusion"),
    "sat_convlstm": lambda: deep.Seq(conv=True, variant="sat", sat_encoder="convlstm"),
    "fusion_convlstm": lambda: deep.Seq(conv=True, variant="fusion", sat_encoder="convlstm"),
    # scaler and loss chosen on validation windows, see pvf/tune_panel.py
    "nhits": lambda: NF("nhits", scaler="identity", loss="mae"),
    "tft": lambda: NF("tft", scaler="identity", loss="mse"),
    "patchtst": lambda: NF("patchtst", scaler="identity", loss="mse"),
    "chronos2": Chronos2,
    "chronos2_ft": lambda: Chronos2(finetune=True),
}

GPU = {"lstm", "cnnlstm", "sat_cnn", "fusion_cnn", "sat_convlstm", "fusion_convlstm",
       "nhits", "tft", "patchtst", "chronos2", "chronos2_ft"}
PANEL = {"nhits", "tft", "patchtst", "chronos2", "chronos2_ft"}
SAT = {"lgbm_sat", "sat_cnn", "fusion_cnn", "sat_convlstm", "fusion_convlstm"}


def make(name: str):
    return BUILD[name]()


def feature_groups(name: str) -> tuple[str, ...]:
    base = ("lag_", "sol_", "cal_", "nwp_")
    return base + ("sat_",) if name == "lgbm_sat" else base
