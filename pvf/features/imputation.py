"""Gap filling for the NWP series at valid time (experiment E2).

All imputers learn from the training period only. We score the reconstruction
error on artificial gaps and the error of the forecasts made with the filled
series. 'prevrun' is in dataset.nwp_grid (fallback).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "nwp_lead_h"]


class Imputer:
    def fit(self, train: pd.DataFrame) -> "Imputer":
        self.cols = _cols(train)
        self.mean = train[self.cols].mean()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


class Mean(Imputer):
    def transform(self, df):
        out = df.copy()
        out[self.cols] = out[self.cols].fillna(self.mean)
        return out


class Interp(Imputer):
    """Linear in time for gaps up to max_gap steps, mean beyond that."""

    def __init__(self, max_gap: int = 24):
        self.max_gap = max_gap

    def transform(self, df):
        out = df.copy()
        x = out[self.cols].interpolate(method="time", limit=self.max_gap, limit_area="inside")
        out[self.cols] = x.fillna(self.mean)
        return out


def _calendar(idx: pd.DatetimeIndex) -> np.ndarray:
    h = idx.hour + idx.minute / 60
    d = idx.dayofyear
    return np.column_stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                            np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25)])


class KNN(Imputer):
    def __init__(self, k: int = 10, max_rows: int = 20000, seed: int = 0):
        self.k, self.max_rows, self.seed = k, max_rows, seed

    def fit(self, train):
        from sklearn.impute import KNNImputer
        super().fit(train)
        x = train[self.cols]
        self.sd = x.std().replace(0, 1).fillna(1)
        z = ((x - self.mean) / self.sd).to_numpy()
        z = np.column_stack([z, _calendar(train.index)])
        z = z[~np.isnan(z).all(axis=1)]
        if len(z) > self.max_rows:
            z = z[np.random.default_rng(self.seed).choice(len(z), self.max_rows, replace=False)]
        self.knn = KNNImputer(n_neighbors=self.k, keep_empty_features=True).fit(z)
        return self

    def transform(self, df):
        out = df.copy()
        z = ((out[self.cols] - self.mean) / self.sd).to_numpy()
        z = np.column_stack([z, _calendar(out.index)])
        rows = np.flatnonzero(np.isnan(z[:, :len(self.cols)]).any(axis=1))
        for chunk in np.array_split(rows, max(1, len(rows) // 5000)):
            if len(chunk):
                z[chunk] = self.knn.transform(z[chunk])
        out[self.cols] = z[:, :len(self.cols)] * self.sd.to_numpy() + self.mean.to_numpy()
        return out


def simulate_gaps(df: pd.DataFrame, cols: list[str], frac: float = 0.1, max_len: int = 12,
                  seed: int = 0) -> np.ndarray:
    """Boolean mask over df[cols] hiding about frac of the observed entries.

    Half of the gaps hide every variable (a lost run), the rest a random subset.
    """
    rng = np.random.default_rng(seed)
    obs = df[cols].notna().to_numpy()
    mask = np.zeros_like(obs)
    target = frac * obs.sum()
    n, m = obs.shape
    while (mask & obs).sum() < target:
        s = rng.integers(0, n)
        e = min(n, s + rng.integers(1, max_len + 1))
        vars_ = np.arange(m) if rng.random() < 0.5 else rng.choice(m, max(1, m // 4), replace=False)
        mask[s:e, vars_] = True
    return mask & obs


class LSTM(Imputer):
    """Bidirectional LSTM trained to rebuild artificially hidden values.

    It is trained inside each fold, on data before the test block.
    """

    def __init__(self, window: int = 48, hidden: int = 128, epochs: int = 30, batch: int = 128, seed: int = 0):
        self.window, self.hidden, self.epochs, self.batch, self.seed = window, hidden, epochs, batch, seed

    def fit(self, train):
        import torch
        from torch import nn
        super().fit(train)
        torch.manual_seed(self.seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        x = train[self.cols]
        self.sd = x.std().replace(0, 1).fillna(1)
        z = ((x - self.mean) / self.sd).to_numpy("float32")
        m = len(self.cols)
        self.net = _BiLSTM(m, self.hidden).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        W = self.window
        starts = np.arange(0, len(z) - W, W // 4)
        rng = np.random.default_rng(self.seed)
        for epoch in range(self.epochs):
            rng.shuffle(starts)
            for b in np.array_split(starts, max(1, len(starts) // self.batch)):
                xb = np.stack([z[s:s + W] for s in b])
                obs = ~np.isnan(xb)
                hide = np.zeros_like(obs)
                for i in range(len(b)):
                    s = rng.integers(0, W)
                    e = min(W, s + rng.integers(1, 13))
                    cols = np.arange(m) if rng.random() < 0.5 else rng.choice(m, max(1, m // 4), replace=False)
                    hide[i, s:e, cols] = True
                    hide[i] |= rng.random((W, m)) < 0.05
                hide &= obs
                inp = np.where(obs & ~hide, xb, 0).astype("float32")
                vis = (obs & ~hide).astype("float32")
                t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.device)
                pred = self.net(t(inp), t(vis))
                target = t(np.nan_to_num(xb))
                w = t(hide.astype("float32")) * 4 + t((obs & ~hide).astype("float32"))
                loss = ((pred - target) ** 2 * w).sum() / w.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def transform(self, df):
        import torch
        out = df.copy()
        z = ((out[self.cols] - self.mean) / self.sd).to_numpy("float32")
        obs = ~np.isnan(z)
        W, n = self.window, len(z)
        acc, cnt = np.zeros_like(z), np.zeros_like(z)
        starts = list(range(0, max(n - W, 0) + 1, W // 2))
        if starts[-1] != max(n - W, 0):
            starts.append(max(n - W, 0))
        self.net.eval()
        with torch.no_grad():
            for b in np.array_split(np.array(starts), max(1, len(starts) // 512)):
                xb = np.stack([z[s:s + W] for s in b])
                ob = ~np.isnan(xb)
                t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.device)
                pred = self.net(t(np.where(ob, xb, 0).astype("float32")), t(ob.astype("float32"))).cpu().numpy()
                for i, s in enumerate(b):
                    acc[s:s + W] += pred[i]
                    cnt[s:s + W] += 1
        rec = acc / np.maximum(cnt, 1)
        z = np.where(obs, z, rec)
        out[self.cols] = z * self.sd.to_numpy() + self.mean.to_numpy()
        return out


try:
    from torch import nn as _nn

    class _BiLSTM(_nn.Module):
        def __init__(self, m, hidden):
            super().__init__()
            self.rnn = _nn.LSTM(2 * m, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
            self.out = _nn.Linear(2 * hidden, m)

        def forward(self, x, vis):
            import torch
            h, _ = self.rnn(torch.cat([x, vis], -1))
            return self.out(h)
except ImportError:
    pass


class Adaptive(Imputer):
    """Per variable, the candidate with the lowest error on gaps simulated in the last 20% of train."""

    def __init__(self, candidates: dict[str, Imputer], seed: int = 0):
        self.candidates, self.seed = candidates, seed

    def fit(self, train):
        super().fit(train)
        cut = int(len(train) * 0.8)
        inner, hold = train.iloc[:cut], train.iloc[cut:]
        mask = simulate_gaps(hold, self.cols, seed=self.seed)
        hidden = hold.copy()
        vals = hidden[self.cols].to_numpy()
        vals[mask] = np.nan
        hidden[self.cols] = vals
        truth = hold[self.cols].to_numpy()
        errs = {}
        for name, imp in self.candidates.items():
            rec = imp.fit(inner).transform(hidden)[self.cols].to_numpy()
            errs[name] = np.array([np.mean((rec[mask[:, j], j] - truth[mask[:, j], j]) ** 2) if mask[:, j].any()
                                   else np.inf for j in range(len(self.cols))])
        names = list(errs)
        best = np.argmin(np.stack([errs[n] for n in names]), axis=0)
        self.choice = {c: names[b] for c, b in zip(self.cols, best)}
        for imp in self.candidates.values():
            imp.fit(train)
        return self

    def transform(self, df):
        out = df.copy()
        filled = {n: imp.transform(df) for n, imp in self.candidates.items()}
        for c, n in self.choice.items():
            out[c] = filled[n][c]
        return out


def spectral_entropy(x: pd.Series) -> float:
    """Normalized entropy of the periodogram: near 0 for smooth, periodic series, near 1 for noise."""
    v = x.interpolate(limit_direction="both").to_numpy(float)
    v = v[~np.isnan(v)]
    if len(v) < 64:
        return np.nan
    v = v - np.polyval(np.polyfit(np.arange(len(v)), v, 1), np.arange(len(v)))
    pw = np.abs(np.fft.rfft(v))[1:] ** 2
    if pw.sum() <= 0:
        return 0.0
    pw = pw / pw.sum()
    return float(-(pw * np.log(pw + 1e-300)).sum() / np.log(len(pw)))


class Predictability(Imputer):
    """LSTM for the more predictable variables, KNN for the rest.

    The LSTM should do better on smooth fields and KNN on noisy ones, so the
    variables are sorted by spectral entropy on the training period and a single
    cut-off is chosen on gaps simulated in the last 20% of train. In our data the
    cut-off nearly always leaves every variable to the LSTM.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.lstm, self.knn = LSTM(seed=seed), KNN(seed=seed)

    def fit(self, train):
        super().fit(train)
        self.entropy = {c: spectral_entropy(train[c]) for c in self.cols}
        cut = int(len(train) * 0.8)
        inner, hold = train.iloc[:cut], train.iloc[cut:]
        mask = simulate_gaps(hold, self.cols, seed=self.seed)
        hidden = hold.copy()
        vals = hidden[self.cols].to_numpy()
        vals[mask] = np.nan
        hidden[self.cols] = vals
        truth = hold[self.cols].to_numpy()
        var = inner[self.cols].var().replace(0, 1).to_numpy()
        err = {}
        for name, imp in (("lstm", self.lstm), ("knn", self.knn)):
            rec = imp.fit(inner).transform(hidden)[self.cols].to_numpy()
            err[name] = np.array([np.mean((rec[mask[:, j], j] - truth[mask[:, j], j]) ** 2) / var[j]
                                  if mask[:, j].any() else 0.0 for j in range(len(self.cols))])
        h = np.array([self.entropy[c] for c in self.cols])
        h = np.where(np.isnan(h), 1.0, h)
        cands = np.r_[-np.inf, np.sort(h)]
        total = [np.where(h <= t, err["lstm"], err["knn"]).sum() for t in cands]
        self.threshold = float(cands[int(np.argmin(total))])
        self.choice = {c: ("lstm" if hc <= self.threshold else "knn") for c, hc in zip(self.cols, h)}
        self.lstm.fit(train)
        self.knn.fit(train)
        return self

    def transform(self, df):
        out = df.copy()
        a, b = self.lstm.transform(df), self.knn.transform(df)
        for c, n in self.choice.items():
            out[c] = (a if n == "lstm" else b)[c]
        return out


def make(name: str, seed: int = 0) -> Imputer | None:
    if name in ("none", "prevrun"):
        return None
    if name == "mean":
        return Mean()
    if name == "interp":
        return Interp()
    if name == "knn":
        return KNN(seed=seed)
    if name == "lstm":
        return LSTM(seed=seed)
    if name == "entropy":
        return Predictability(seed)
    if name == "adaptive":
        return Adaptive({"mean": Mean(), "interp": Interp(), "knn": KNN(seed=seed), "lstm": LSTM(seed=seed)}, seed)
    raise ValueError(name)


def score(imp: Imputer, train: pd.DataFrame, test: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Per-variable MSE on artificial gaps in test, divided by the train variance."""
    imp.fit(train)
    cols = imp.cols
    mask = simulate_gaps(test, cols, seed=seed)
    hidden = test.copy()
    vals = hidden[cols].to_numpy()
    vals[mask] = np.nan
    hidden[cols] = vals
    rec = imp.transform(hidden)[cols].to_numpy()
    truth = test[cols].to_numpy()
    var = train[cols].var().to_numpy()
    rows = []
    for j, c in enumerate(cols):
        mj = mask[:, j]
        if mj.any():
            mse = float(np.mean((rec[mj, j] - truth[mj, j]) ** 2))
            rows.append({"var": c, "n": int(mj.sum()), "mse": mse, "nmse": mse / var[j] if var[j] > 0 else np.nan})
    return pd.DataFrame(rows)
