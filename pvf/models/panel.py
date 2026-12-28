"""Global models trained on all plants at once: neuralforecast and Chronos-2.

Each call takes all the plants of a fold and returns (plant, issue, lead,
yhat[, quantiles]) for the test block, so these classes do not follow the Model
interface of the per-plant models. NWP covariates are those of the center cell,
with gaps interpolated because the libraries do not accept missing covariates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pvf.data.dataset import GEO, PlantData, Regime

COV_GEO = ["sol_cs", "sol_elev", "cal_hsin", "cal_hcos", "cal_dsin", "cal_dcos"]


def covariates(d: PlantData) -> pd.DataFrame:
    nwp = d.nwp[[c for c in d.nwp.columns if c.endswith("_c")]]
    nwp = nwp.interpolate(limit_direction="both").fillna(0)
    return pd.concat([d.geo[COV_GEO], nwp], axis=1).astype("float32")


def _span(reg: Regime) -> tuple[int, int]:
    """(h, offset): steps predicted from the cutoff and the first step we keep."""
    if reg.kind == "intraday":
        return reg.horizon, 0
    # cutoff is the 09-10 UTC interval; D+1 starts 14 steps later
    skip = (24 - reg.issue_hour) * reg.per_hour
    return skip + reg.horizon, skip


def _issues(d: PlantData, start, end) -> pd.DatetimeIndex:
    issue, _ = d.issue_positions()
    t = d.grid[issue]
    return t[(t >= start) & (t < end)]


class NF:
    """neuralforecast TFT, NHITS or PatchTST through cross_validation (no refit).

    Power is already divided by capacity, so by default the windows are not
    scaled (identity) and the covariates are standardized globally. With robust
    or standard scaling per window the models lose the level of the day and end
    up close to persistence. The scaler and the loss of each model were chosen
    on the validation windows (pvf/tune_panel.py, results/_tune/nf_val.csv).
    """

    def __init__(self, kind: str, max_steps: int = 3000, input_days: int = 2, scaler: str = "identity",
                 loss: str = "mae", **params):
        self.kind, self.max_steps, self.input_days, self.params = kind, max_steps, input_days, params
        self.scaler, self.loss = scaler, loss

    def _model(self, reg: Regime, h: int, futr: list[str], seed: int):
        from neuralforecast import models as M
        from neuralforecast.losses.pytorch import MAE, MSE
        loss = {"mae": MAE, "mse": MSE}[self.loss]
        common = dict(h=h, input_size=self.input_days * 24 * reg.per_hour, max_steps=self.max_steps,
                      val_check_steps=100, early_stop_patience_steps=10, scaler_type=self.scaler,
                      loss=loss(), valid_loss=loss(),
                      random_seed=seed, batch_size=32, windows_batch_size=512, enable_progress_bar=False,
                      logger=False, enable_checkpointing=False)
        common.update(self.params)
        if self.kind == "tft":
            return M.TFT(futr_exog_list=futr, hidden_size=64, **common)
        if self.kind == "nhits":
            return M.NHITS(futr_exog_list=futr, **common)
        if self.kind == "patchtst":
            return M.PatchTST(**common)
        raise ValueError(self.kind)

    def run(self, datas: dict[int, PlantData], start, end, val_days: int, seed: int) -> pd.DataFrame:
        from neuralforecast import NeuralForecast
        reg = next(iter(datas.values())).reg
        h, skip = _span(reg)
        issues = {p: _issues(d, start, end) for p, d in datas.items()}
        issues = {p: v for p, v in issues.items() if len(v)}
        datas = {p: datas[p] for p in issues}
        # neuralforecast counts test windows from the end of each series, so all must end together
        last_issue = min(v.max() for v in issues.values())
        first_issue = max(v.min() for v in issues.values())
        df_end = last_issue - reg.step + h * reg.step
        # covariates standardized with pooled statistics from before the block, so that
        # scaler_type="identity" works on capacity-normalized power and raw-unit NWP
        past = pd.concat([covariates(d)[d.grid < start] for d in datas.values()])
        mu, sd = past.mean(), past.std().replace(0, 1).fillna(1)
        frames = []
        for p, d in datas.items():
            cov = (covariates(d) - mu) / sd
            y = pd.Series(d.p, index=d.grid)
            f = pd.DataFrame({"unique_id": str(p), "ds": d.grid.tz_localize(None), "y": y.fillna(0).to_numpy(),
                              "available_mask": y.notna().astype(int).to_numpy()})
            f = pd.concat([f, cov.reset_index(drop=True)], axis=1)
            frames.append(f[(d.grid < df_end + reg.step)])
        df = pd.concat(frames, ignore_index=True)
        futr = [] if self.kind == "patchtst" else list(covariates(next(iter(datas.values()))).columns)
        if not futr:
            df = df[["unique_id", "ds", "y", "available_mask"]]
        test_size = int((df_end - (first_issue - reg.step)) / reg.step)
        step_size = reg.per_hour if reg.kind == "intraday" else 24 * reg.per_hour
        test_size -= (test_size - h) % step_size
        nf = NeuralForecast(models=[self._model(reg, h, futr, seed)], freq=reg.freq.replace("1h", "h"))
        cv = nf.cross_validation(df=df, val_size=val_days * 24 * reg.per_hour, test_size=test_size,
                                 step_size=step_size, n_windows=None, refit=False)
        col = [c for c in cv.columns if c not in ("unique_id", "ds", "cutoff", "y")][0]
        cv["issue"] = (cv["cutoff"] + reg.step).dt.tz_localize("UTC")
        k = ((cv["ds"] - cv["cutoff"]) / reg.step).astype(int)
        cv = cv[k > skip]
        out = pd.DataFrame({"plant": cv["unique_id"].astype(int), "issue": cv["issue"],
                            "lead": (k[k > skip] - skip).astype("int16"), "yhat": cv[col].to_numpy()})
        return out


class Chronos2:
    """Chronos-2 with the same covariates as the other global models.

    Zero-shot by default; with finetune=True a LoRA copy is trained on every
    plant's history before the test block (val tail for model selection).
    """

    levels = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]

    def __init__(self, model_id: str = "amazon/chronos-2", context_days: int = 7, batch: int = 256,
                 finetune: bool = False, steps: int = 1000):
        self.model_id, self.context_days, self.batch = model_id, context_days, batch
        self.finetune, self.steps = finetune, steps

    def _tune(self, pipe, datas, start, val_days):
        from pvf import config
        cut = start - pd.Timedelta(days=val_days)
        h = max(_span(d.reg)[0] for d in datas.values())

        def series(d, until):
            m = d.grid < until
            cov = covariates(d)[m]
            return {"target": d.p[m], "past_covariates": {c: cov[c].to_numpy() for c in cov.columns},
                    "future_covariates": {c: None for c in cov.columns}}

        train = [series(d, cut) for d in datas.values()]
        val = [series(d, start) for d in datas.values()]
        out = config.results_dir("_tmp", f"chronos_ft_{start:%Y%m%d}")
        return pipe.fit(train, prediction_length=h, validation_inputs=val, finetune_mode="lora",
                        learning_rate=1e-5, num_steps=self.steps, batch_size=64, output_dir=str(out),
                        context_length=self.context_days * 24 * next(iter(datas.values())).reg.per_hour)

    def _pipe(self):
        import torch
        from chronos import Chronos2Pipeline
        if not hasattr(self, "pipe"):
            self.pipe = Chronos2Pipeline.from_pretrained(self.model_id,
                                                         device_map="cuda" if torch.cuda.is_available() else "cpu")
        return self.pipe

    def run(self, datas: dict[int, PlantData], start, end, val_days: int, seed: int) -> pd.DataFrame:
        pipe = self._pipe()
        if self.finetune:
            import torch
            torch.manual_seed(seed)
            pipe = self._tune(pipe, datas, start, val_days)
        out = []
        for p, d in datas.items():
            reg = d.reg
            h, skip = _span(reg)
            L = self.context_days * 24 * reg.per_hour
            cov = covariates(d).to_numpy("float32")
            names = list(covariates(d).columns)
            pos = np.flatnonzero(d.grid.isin(_issues(d, start, end)))
            pos = pos[pos >= L]
            for chunk in np.array_split(pos, max(1, len(pos) // self.batch)):
                inputs = []
                for t in chunk:
                    inputs.append({
                        "target": d.p[t - L:t],
                        "past_covariates": {n: cov[t - L:t, j] for j, n in enumerate(names)},
                        "future_covariates": {n: cov[t:t + h, j] for j, n in enumerate(names)},
                    })
                # one tensor per input, shaped (variates, h, levels)
                q, _ = pipe.predict_quantiles(inputs, prediction_length=h, quantile_levels=self.levels,
                                              batch_size=self.batch)
                q = np.stack([x.float().cpu().numpy()[0] for x in q])
                for i, t in enumerate(chunk):
                    for k in range(skip, h):
                        out.append((p, d.grid[t], k - skip + 1, *q[i, k]))
        cols = ["plant", "issue", "lead"] + [f"q{l:g}" for l in self.levels]
        res = pd.DataFrame(out, columns=cols)
        res["yhat"] = res["q0.5"]
        return res
