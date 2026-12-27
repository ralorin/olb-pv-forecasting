"""Sequence models in PyTorch.

All of them share one layout: an encoder over the recent past (PV, clear-sky
index, sun geometry), an optional satellite encoder over the last few
clear-sky-index fields, and a per-lead head that also sees the covariates
known for that lead (NWP and geometry). The variant decides which encoders
exist, so the modality study (tab-only, sat-only, fusion) changes inputs and
nothing else.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from pvf.models.base import Fold, Model

try:
    import torch
    from torch import nn
except ImportError:  # the tabular side must work without torch
    torch = None
    nn = None


def _need_torch():
    if torch is None:
        raise ImportError("this model needs torch")


class Scaler:
    def fit(self, x: np.ndarray):
        axes = tuple(range(x.ndim - 1))
        self.mu = np.nanmean(x, axis=axes, keepdims=True)
        sd = np.nanstd(x, axis=axes, keepdims=True)
        self.sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.nan_to_num((x - self.mu) / self.sd).astype("float32")


if nn is not None:
    class ConvLSTMCell(nn.Module):
        def __init__(self, cin, ch, k=3):
            super().__init__()
            self.ch = ch
            self.conv = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2)

        def forward(self, x, state):
            h, c = state
            i, f, o, g = self.conv(torch.cat([x, h], 1)).chunk(4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            return h, c

    class SatEncoder(nn.Module):
        """(B, T, g, g) clear-sky-index fields to a vector."""

        def __init__(self, kind: str = "cnn", ch: int = 16, out: int = 32):
            super().__init__()
            self.kind = kind
            if kind == "convlstm":
                self.cell = ConvLSTMCell(1, ch)
                self.ch = ch
            else:
                self.cnn = nn.Sequential(nn.Conv2d(1, ch, 3, padding=1), nn.ReLU(),
                                         nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(3))
                self.rnn = nn.LSTM(ch * 9, out, batch_first=True)
            self.proj = nn.Linear(ch * 9, out)

        def forward(self, f):
            B, T, g, _ = f.shape
            if self.kind == "convlstm":
                h = f.new_zeros(B, self.ch, g, g)
                c = torch.zeros_like(h)
                for t in range(T):
                    h, c = self.cell(f[:, t:t + 1], (h, c))
                return self.proj(nn.functional.adaptive_avg_pool2d(h, 3).flatten(1))
            z = self.cnn(f.reshape(B * T, 1, g, g)).reshape(B, T, -1)
            _, (h, _) = self.rnn(z)
            return h[-1]

    class Net(nn.Module):
        def __init__(self, fp, ff, H, hidden=64, conv=False, sat=None, use_past=True):
            super().__init__()
            self.H, self.conv, self.use_past = H, conv, use_past
            enc = 0
            if use_past:
                if conv:
                    self.pconv = nn.Sequential(nn.Conv1d(fp, hidden, 3, padding=1), nn.ReLU(),
                                               nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU())
                    self.rnn = nn.LSTM(hidden, hidden, batch_first=True)
                else:
                    self.rnn = nn.LSTM(fp, hidden, num_layers=2, batch_first=True, dropout=0.1)
                enc += hidden
            self.sat = SatEncoder(sat) if sat else None
            enc += 32 if sat else 0
            self.fconv = nn.Conv1d(ff, hidden, 3, padding=1) if conv else nn.Linear(ff, hidden)
            self.lead = nn.Embedding(H, 8)
            self.head = nn.Sequential(nn.Linear(enc + hidden + 8, hidden), nn.ReLU(), nn.Dropout(0.1),
                                      nn.Linear(hidden, 1))

        def forward(self, past, fut, fields=None):
            B = fut.shape[0]
            parts = []
            if self.use_past:
                x = self.pconv(past.transpose(1, 2)).transpose(1, 2) if self.conv else past
                _, (h, _) = self.rnn(x)
                parts.append(h[-1])
            if self.sat is not None:
                parts.append(self.sat(fields))
            ctx = torch.cat(parts, 1)[:, None, :].expand(B, self.H, -1) if parts else fut.new_zeros(B, self.H, 0)
            fz = self.fconv(fut.transpose(1, 2)).transpose(1, 2) if self.conv else self.fconv(fut)
            lead = self.lead.weight[None].expand(B, -1, -1)
            return self.head(torch.cat([ctx, torch.relu(fz), lead], 2)).squeeze(-1)


def issues_of(rows: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(rows["issue"].unique())


def to_rows(issues: pd.DatetimeIndex, pred: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
    pos = pd.Series(np.arange(len(issues)), index=issues).reindex(rows["issue"]).to_numpy()
    out = np.full(len(rows), np.nan)
    ok = ~np.isnan(pos)
    out[ok] = pred[pos[ok].astype(int), rows["lead"].to_numpy()[ok] - 1]
    return out


class Seq(Model):
    """LSTM or CNN-LSTM, optionally with a satellite encoder.

    variant: 'tab' (PV past + NWP), 'sat' (PV past + satellite, geometry only
    in the future covariates), 'fusion' (all of it).
    """
    stochastic = True

    def __init__(self, conv: bool = False, variant: str = "tab", sat_encoder: str = "cnn", hidden: int = 64,
                 epochs: int = 60, patience: int = 8, batch: int = 256, lr: float = 1e-3, sat_steps: int = 4):
        self.conv, self.variant, self.sat_encoder = conv, variant, sat_encoder
        self.hidden, self.epochs, self.patience, self.batch, self.lr = hidden, epochs, patience, batch, lr
        self.sat_steps = sat_steps

    def _arrays(self, fold: Fold, rows: pd.DataFrame):
        (plant,) = rows["plant"].unique()
        data = fold.data[int(plant)]
        nwp = [] if self.variant == "sat" else [c for c in fold.features if c.startswith("nwp_")]
        w = data.windows(issues_of(rows), nwp_cols=nwp, sat_steps=self.sat_steps)
        return w

    def _tensors(self, w, device):
        t = {"past": self.sp(w["past"]), "future": self.sf(w["future"]),
             "y": np.nan_to_num(w["y"]).astype("float32"), "mask": w["mask"].astype("float32")}
        if self.variant != "tab":
            t["fields"] = np.nan_to_num(w["fields"]).astype("float32")
        return {k: torch.from_numpy(v).to(device) for k, v in t.items()}

    def fit(self, fold: Fold):
        _need_torch()
        torch.manual_seed(fold.seed)
        np.random.seed(fold.seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        wf, wv = self._arrays(fold, fold.fit), self._arrays(fold, fold.val)
        self.sp, self.sf = Scaler().fit(wf["past"]), Scaler().fit(wf["future"])
        tf, tv = self._tensors(wf, self.device), self._tensors(wv, self.device)
        sat = self.sat_encoder if self.variant != "tab" else None
        self.net = Net(wf["past"].shape[2], wf["future"].shape[2], fold.reg.horizon, self.hidden, self.conv,
                       sat).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        best, best_state, wait = np.inf, None, 0
        n = tf["y"].shape[0]
        for _ in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(n, device=self.device).split(self.batch):
                loss = self._loss({k: v[idx] for k, v in tf.items()})
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = float(np.mean([self._loss({k: v[i] for k, v in tv.items()}).item()
                                    for i in torch.arange(tv["y"].shape[0], device=self.device).split(4096)]))
            if vl < best - 1e-6:
                best, best_state, wait = vl, copy.deepcopy(self.net.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def _loss(self, b):
        pred = self.net(b["past"], b["future"], b.get("fields"))
        return ((pred - b["y"]) ** 2 * b["mask"]).sum() / b["mask"].sum().clamp(min=1)

    def predict(self, rows, fold):
        w = self._arrays(fold, rows)
        t = self._tensors(w, self.device)
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in torch.arange(t["y"].shape[0], device=self.device).split(4096):
                out.append(self.net(t["past"][i], t["future"][i], t["fields"][i] if "fields" in t else None).cpu().numpy())
        return to_rows(w["issue"], np.concatenate(out), rows)
