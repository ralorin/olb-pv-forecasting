"""Satellite irradiance around each plant from the CAMS radiation service.

CAMS-RAD (Heliosat-4 on Meteosat) is served as point time series, so the
field is a g x g lattice of points with the GFS window's spacing. It stands in
for the MSG imagery an operational nowcaster would read in near real time.

Needs an ADS account and ~/.cdsapirc with
    url: https://ads.atmosphere.copernicus.eu/api
    key: <personal access token>
"""
from __future__ import annotations

import io
import sys
import time

import numpy as np
import pandas as pd

from pvf import config

DATASET = "cams-solar-radiation-timeseries"


def points(lat: float, lon: float, n: int, step: float) -> list[tuple[int, int, float, float]]:
    r = n // 2
    return [(i, j, round(lat + (r - i) * step, 4), round(lon + (j - r) * step, 4))
            for i in range(n) for j in range(n)]


def raw_path(plant: int, i: int, j: int):
    return config.data_dir("raw", "cams", str(plant), f"{i}_{j}.csv")


def download(plant: int, meta: dict) -> None:
    import cdsapi
    c = config.load()["cams"]
    client = cdsapi.Client(quiet=True)
    lat, lon = meta["coords"]
    for i, j, la, lo in points(lat, lon, c["grid"], c["step_deg"]):
        dest = raw_path(plant, i, j)
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = {"sky_type": "observed_cloud", "location": {"latitude": la, "longitude": lo},
               "altitude": ["-999."], "date": [f"{c['start']}/{c['end']}"], "time_step": "15minute",
               "time_reference": "universal_time", "format": "csv"}
        for attempt in range(4):
            try:
                client.retrieve(DATASET, req, str(dest) + ".part")
                (dest.parent / (dest.name + ".part")).replace(dest)
                print(f"ok {plant} {i},{j}", flush=True)
                break
            except Exception as exc:  # the ADS queue fails now and then
                print(f"retry {attempt + 1} {plant} {i},{j}: {exc}", file=sys.stderr, flush=True)
                time.sleep(60 * (attempt + 1))


def parse(path) -> pd.DataFrame:
    """15 min GHI and clear-sky GHI in W/m2, indexed by interval start (UTC)."""
    text = path.read_text()
    lines = text.splitlines()
    head = [k for k, l in enumerate(lines) if l.startswith("# Observation period")][-1]
    cols = [c.strip() for c in lines[head][2:].split(";")]
    df = pd.read_csv(io.StringIO("\n".join(lines[head + 1:])), sep=";", names=cols)
    start = pd.to_datetime(df["Observation period"].str.split("/").str[0], utc=True)
    wh = pd.Timedelta("15min") / pd.Timedelta("1h")
    return pd.DataFrame({"ghi": df["GHI"].to_numpy() / wh, "ghi_cs": df["Clear sky GHI"].to_numpy() / wh},
                        index=start)


def fields(plant: int, freq: str) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Clear-sky index and GHI cubes (time, g, g) at the regime frequency."""
    n = config.load()["cams"]["grid"]
    kc, ghi, idx = None, None, None
    for i in range(n):
        for j in range(n):
            d = parse(raw_path(plant, i, j)).resample(freq).mean()
            if kc is None:
                idx = d.index
                kc = np.full((len(idx), n, n), np.nan, "float32")
                ghi = np.full((len(idx), n, n), np.nan, "float32")
            d = d.reindex(idx)
            with np.errstate(divide="ignore", invalid="ignore"):
                kc[:, i, j] = np.where(d["ghi_cs"] > 50, d["ghi"] / d["ghi_cs"], np.nan)
            ghi[:, i, j] = d["ghi"] / 1000
    return np.clip(kc, 0, 1.5), ghi, idx


def motion(prev: np.ndarray, cur: np.ndarray, max_shift: int = 2) -> tuple[float, float]:
    """Integer shift (di, dj) that best maps prev onto cur."""
    best, arg = np.inf, (0.0, 0.0)
    n = cur.shape[0]
    for di in range(-max_shift, max_shift + 1):
        for dj in range(-max_shift, max_shift + 1):
            a = cur[max(di, 0):n + min(di, 0), max(dj, 0):n + min(dj, 0)]
            b = prev[max(-di, 0):n + min(-di, 0), max(-dj, 0):n + min(-dj, 0)]
            e = np.nanmean((a - b) ** 2)
            if np.isfinite(e) and e < best:
                best, arg = e, (float(di), float(dj))
    return arg


def _bilinear(f: np.ndarray, i: float, j: float) -> float:
    n = f.shape[0]
    i, j = min(max(i, 0), n - 1), min(max(j, 0), n - 1)
    i0, j0 = int(np.floor(i)), int(np.floor(j))
    i1, j1 = min(i0 + 1, n - 1), min(j0 + 1, n - 1)
    a, b = i - i0, j - j0
    return float((1 - a) * (1 - b) * f[i0, j0] + (1 - a) * b * f[i0, j1] + a * (1 - b) * f[i1, j0] + a * b * f[i1, j1])


def features(plant: int, freq: str, horizon: int, per_hour: int) -> pd.DataFrame:
    """Grid-aligned satellite columns for dataset.PlantData.with_extra."""
    kc, ghi, idx = fields(plant, freq)
    T, n, _ = kc.shape
    c = n // 2
    cols = {"sat_kc_c": kc[:, c, c], "sat_ghi_c": ghi[:, c, c]}
    for w in (3, n):
        r = w // 2
        blk = kc[:, c - r:c + r + 1, c - r:c + r + 1].reshape(T, -1)
        with np.errstate(all="ignore"):
            cols[f"sat_kc_m{w}"] = np.nanmean(blk, 1)
            cols[f"sat_kc_s{w}"] = np.nanstd(blk, 1)
    cols["sat_dkc"] = np.r_[np.nan * np.ones(per_hour), kc[per_hour:, c, c] - kc[:-per_hour, c, c]]
    # advection: motion over the last hour, then look upwind of the plant for each lead
    adv = np.full((T, horizon), np.nan, "float32")
    for t in range(per_hour, T):
        if np.isnan(kc[t, c, c]):
            continue
        di, dj = motion(kc[t - per_hour], kc[t])
        vi, vj = di / per_hour, dj / per_hour
        f = np.where(np.isnan(kc[t]), np.nanmean(kc[t]), kc[t])
        for h in range(1, horizon + 1):
            adv[t, h - 1] = _bilinear(f, c - vi * h, c - vj * h)
    out = pd.DataFrame(cols, index=idx)
    for h in range(horizon):
        out[f"adv_{h + 1}"] = adv[:, h]
    flat = kc.reshape(T, -1)
    for k in range(flat.shape[1]):
        out[f"fld_{k:02d}"] = flat[:, k]
    return out.astype("float32")


def path(plant: int, regime: str):
    return config.data_dir("interim", "cams", regime, f"{plant}.parquet")


def available(plant: int) -> bool:
    n = config.load()["cams"]["grid"]
    return all(raw_path(plant, i, j).exists() for i in range(n) for j in range(n))


def main() -> None:
    from pvf.data import targets
    meta = targets.metadata()
    what = sys.argv[1] if len(sys.argv) > 1 else "download"
    plants = [int(p) for p in sys.argv[2:]] or config.load()["plants"]
    for p in plants:
        if what == "download":
            download(p, meta[str(p)])
        else:
            for name in ("id1h", "id15"):
                r = config.regime(name)
                per_hour = int(pd.Timedelta("1h") / pd.Timedelta(r["freq"]))
                df = features(p, r["freq"], r["horizon"], per_hour)
                dest = path(p, name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(dest)
                print(p, name, df.shape, flush=True)


if __name__ == "__main__":
    main()
