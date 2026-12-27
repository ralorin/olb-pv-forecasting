"""GFS forecasts per plant as a tidy parquet (run, lead_h, valid, features).

pvf.data.ncar downloads the archive and reduces each variable to the value at the
plant cell and the mean and std over square windows around it. This module
stores the result and picks the run to use for each target time.
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

from pvf import config


def _grid_stats(arr: np.ndarray, windows: list[int]) -> dict[str, np.ndarray]:
    n, h, w = arr.shape
    ci, cj = h // 2, w // 2
    out = {"c": arr[:, ci, cj]}
    for k in windows:
        r = k // 2
        block = arr[:, max(ci - r, 0):ci + r + 1, max(cj - r, 0):cj + r + 1].reshape(n, -1)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN leads, e.g. averages at f000
            out[f"m{k}"] = np.nanmean(block, axis=1)
            out[f"s{k}"] = np.nanstd(block, axis=1)
    return out


def path(plant: int, store: str = "main"):
    return config.data_dir("interim", "gfs" if store == "main" else f"gfs_{store}", f"{plant}.parquet")


def load(plant: int, store: str = "main") -> pd.DataFrame:
    return pd.read_parquet(path(plant, store))


def at_valid_times(gfs: pd.DataFrame, valid: pd.DatetimeIndex, run: pd.DatetimeIndex) -> pd.DataFrame:
    """NWP features at each valid time, taken from the given run.

    Leads in the parquet are hourly; times in between are linearly interpolated
    between the two surrounding hours of the same run.
    """
    feats = [c for c in gfs.columns if c not in ("run", "lead_h", "valid")]
    idx = gfs.set_index(["run", "valid"])[feats].sort_index()
    lo = valid.floor("1h")
    hi = lo + pd.Timedelta(hours=1)
    w = ((valid - lo) / pd.Timedelta(hours=1)).to_numpy()[:, None]
    a = idx.reindex(pd.MultiIndex.from_arrays([run, lo])).to_numpy(dtype="float64")
    b = idx.reindex(pd.MultiIndex.from_arrays([run, hi])).to_numpy(dtype="float64")
    vals = np.where(w > 0, (1 - w) * a + w * b, a)
    out = pd.DataFrame(vals.astype("float32"), index=valid, columns=[f"nwp_{c}" for c in feats])
    out["nwp_lead_h"] = ((valid - run) / pd.Timedelta(hours=1)).to_numpy()
    return out


def intraday_run(target: pd.DatetimeIndex, latency_h: float, max_lead_h: float) -> pd.DatetimeIndex:
    """Newest 6-hourly run already out at the earliest issue time that reaches target.

    The run depends only on the target time, so every model and every lead
    sees the same NWP series and none of them can use a run issued later.
    """
    return (target - pd.Timedelta(hours=max_lead_h + latency_h)).floor("6h")


def dayahead_run(target: pd.DatetimeIndex, run_hour: int = 0) -> pd.DatetimeIndex:
    """Run of the issue day D for targets on D+1."""
    return target.floor("1D") - pd.Timedelta(days=1) + pd.Timedelta(hours=run_hour)


def main() -> None:
    cfg = config.load()
    args = sys.argv[1:]
    store = "long" if "--long" in args else "main"      # --long: extra leads for E2o
    plants = [int(p) for p in args if p != "--long"] or cfg["plants"]
    from pvf.data import ncar
    for p, df in ncar.build_all(plants, store).items():
        out = path(p, store)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out)
        print(p, df.shape, df["run"].min(), df["run"].max(), "leads", df["lead_h"].min(), df["lead_h"].max(), flush=True)


if __name__ == "__main__":
    main()
