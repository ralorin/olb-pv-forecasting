import numpy as np
import pandas as pd
import pytest

from pvf.data import dataset as ds
from pvf.data import solar

LAT, LON = 40.3, -3.9


def synthetic_gfs(start, end, seed=0, drop_runs=0.0):
    """Tidy GFS-like frame: runs every 6 h, hourly leads 0-48, three variables."""
    rng = np.random.default_rng(seed)
    runs = pd.date_range(start, end, freq="6h", tz="UTC")
    if drop_runs:
        runs = runs[rng.random(len(runs)) > drop_runs]
    rows = []
    for r in runs:
        lead = np.arange(0, 49)
        valid = r + pd.to_timedelta(lead, unit="h")
        el = solar.position(valid, LAT, LON)["elevation"].to_numpy()
        cs = solar.ghi_clear(el)
        cloud = np.clip(0.5 + 0.4 * np.sin(valid.dayofyear.to_numpy() / 7.0) + rng.normal(0, 0.1, len(lead)), 0, 1)
        rows.append(pd.DataFrame({"run": r, "lead_h": lead.astype(float), "valid": valid,
                                  "dswrf_c": cs * (1 - 0.7 * cloud), "tcc_c": cloud * 100,
                                  "t2m_c": 285 + 8 * np.sin(2 * np.pi * valid.dayofyear.to_numpy() / 365)}))
    return pd.concat(rows, ignore_index=True)


def synthetic_plant(freq="1h", days=400, seed=0, kind="intraday", horizon=6, history=24):
    rng = np.random.default_rng(seed)
    step = pd.Timedelta(freq)
    grid = pd.date_range("2021-01-01", periods=int(days * pd.Timedelta("1D") / step), freq=step, tz="UTC")
    geo = ds.geometry(grid, LAT, LON, step)
    k = np.empty(len(grid))
    k[0] = 0.7
    for i in range(1, len(grid)):
        k[i] = np.clip(0.97 * k[i - 1] + 0.03 * 0.7 + rng.normal(0, 0.05), 0.1, 1.0)
    p = pd.Series(0.8 * k * geo["sol_cs"].to_numpy(), index=grid)
    p[rng.random(len(p)) < 0.02] = np.nan
    reg = ds.Regime("test", kind, step, horizon, history, latency_h=5.0)
    gfs = synthetic_gfs(grid[0] - pd.Timedelta("2D"), grid[-1], seed)
    nwp = ds.nwp_grid(gfs, grid, reg)
    return ds.PlantData(1, p, nwp, geo, reg)


@pytest.fixture(scope="session")
def plant1h():
    return synthetic_plant()


@pytest.fixture(scope="session")
def plant_da():
    return synthetic_plant(kind="dayahead", horizon=24, history=48)
