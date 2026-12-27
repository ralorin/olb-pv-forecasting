"""GFS 0.25 deg forecasts from the public NCAR archive (dataset d084001).

The archive keeps every 00/06/12/18Z run since 2015 at 3-hourly leads. Its
THREDDS subset service cuts each file to a box around the plants and to the
variables below, so one (run, lead) weighs ~0.3 MB instead of ~500 MB.

download  one HDF5 per day with the box for every run and lead. Days already on
          disk are skipped, so the download can be stopped and resumed.
build     per plant, the 9x9 window around the plant cell reduced to the centre
          value and the mean and std over 3x3 and 9x9.
          Period averages become 3-hourly means and every run is interpolated
          to hourly leads, so gfs.at_valid_times works unchanged.
"""
from __future__ import annotations

import argparse
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests

from pvf import config
from pvf.data import solar

# short name: (NCSS name before the March 2021 GFS upgrade, after), kind, level (m)
VARS = {
    "dswrf": (("Downward_Shortwave_Radiation_Flux_surface",) * 2, "avg", None),
    "dlwrf": (("Downward_Longwave_Radiation_Flux_surface",) * 2, "avg", None),
    "uswrf": (("Upward_Shortwave_Radiation_Flux_surface",) * 2, "avg", None),
    "uswrf_toa": (("Upward_Shortwave_Radiation_Flux_atmosphere_top",) * 2, "avg", None),
    "tcdc": (("Total_cloud_cover_entire_atmosphere",) * 2, "avg", None),
    "lcdc": (("Total_cloud_cover_low_cloud", "Low_cloud_cover_low_cloud"), "avg", None),
    "mcdc": (("Total_cloud_cover_middle_cloud", "Medium_cloud_cover_middle_cloud"), "avg", None),
    "hcdc": (("Total_cloud_cover_high_cloud", "High_cloud_cover_high_cloud"), "avg", None),
    "bcdc": (("Total_cloud_cover_boundary_layer_cloud",) * 2, "avg", None),
    "t2m": (("Temperature_height_above_ground",) * 2, "inst", 2.0),
    "d2m": (("Dewpoint_temperature_height_above_ground",) * 2, "inst", 2.0),
    "rh2m": (("Relative_humidity_height_above_ground",) * 2, "inst", 2.0),
    "u10": (("u-component_of_wind_height_above_ground",) * 2, "inst", 10.0),
    "v10": (("v-component_of_wind_height_above_ground",) * 2, "inst", 10.0),
    "gust": (("Wind_speed_gust_surface",) * 2, "inst", None),
    "pwat": (("Precipitable_water_entire_atmosphere_single_layer",) * 2, "inst", None),
    "sp": (("Pressure_surface",) * 2, "inst", None),
    "mslp": (("Pressure_reduced_to_MSL_msl",) * 2, "inst", None),
    "vis": (("Visibility_surface",) * 2, "inst", None),
    "hpbl": (("Planetary_Boundary_Layer_Height_surface",) * 2, "inst", None),
    "cwat": (("Cloud_water_entire_atmosphere_single_layer",) * 2, "inst", None),
    "sunsd": (("Sunshine_Duration_surface",) * 2, "inst", None),
    "cdcc": (("Total_cloud_cover_convective_cloud",) * 2, "inst", None),
    "prate": (("Precipitation_rate_surface",) * 2, "inst", None),
}
NO_ANALYSIS = {"cdcc"}          # not in the f000 files, like the period averages
UPGRADE = pd.Timestamp("2021-03-22 12:00", tz="UTC")   # GFS v16, renamed the cloud layers
RUN_HOURS = (0, 6, 12, 18)
STEP_H = 3


def settings(store: str = "main") -> dict:
    """Download and build settings. The 'long' store adds the leads past the main
    store for the test period only, for the older-run fallback chain of E2o."""
    s = dict(config.load()["gfs"]["ncar"])
    s["max_lead_h"] = {int(k): int(v) for k, v in s["max_lead_h"].items()}
    s["min_lead_h"] = {h: 0 for h in RUN_HOURS}
    if store == "long":
        long = s["long"]
        s["min_lead_h"] = dict(s["max_lead_h"])     # the boundary lead again, for interpolation
        s["max_lead_h"] = {h: int(long["max_lead_h"]) for h in RUN_HOURS}
        s["start"], s["end"] = long["start"], long["end"]
    s["store"] = store
    s["leads"] = list(range(0, max(s["max_lead_h"].values()) + 1, STEP_H))
    return s


def url(base: str, run: pd.Timestamp, lead: int) -> str:
    return f"{base}/{run:%Y}/{run:%Y%m%d}/gfs.0p25.{run:%Y%m%d%H}.f{lead:03d}.grib2"


def names_for(run: pd.Timestamp, lead: int, era: int | None = None) -> dict[str, str]:
    """NCSS variable names in the file of this run and lead."""
    era = int(run >= UPGRADE) if era is None else era
    out = {}
    for k, (names, kind, _) in VARS.items():
        if lead == 0 and (kind == "avg" or k in NO_ANALYSIS):
            continue
        name = names[era]
        if kind == "avg":
            # GFS averages restart every 6 h: f003 holds 0-3 h, f006 holds 0-6 h
            name = f"{name}_{3 if lead % 6 == 3 else 6}_Hour_Average"
        out[k] = name
    return out


def parse(content: bytes, names: dict[str, str]) -> tuple[dict[str, np.ndarray], float, np.ndarray, np.ndarray]:
    """Fields (lat x lon), start hour of the averaging period, lat and lon."""
    import netCDF4

    fields, start = {}, np.nan
    with netCDF4.Dataset("mem", memory=content) as f:
        lat = np.asarray(f.variables["latitude"][:], dtype="float64")
        lon = (np.asarray(f.variables["longitude"][:], dtype="float64") + 180) % 360 - 180
        for k, name in names.items():
            v = f.variables[name]
            a = np.ma.filled(v[:].astype("float32"), np.nan)
            dims = list(v.dimensions)
            level = VARS[k][2]
            hd = [i for i, d in enumerate(dims) if d.startswith("height")]
            if hd:
                heights = np.asarray(f.variables[dims[hd[0]]][:], dtype="float64")
                hit = np.flatnonzero(np.isclose(heights, level))
                if not len(hit):
                    raise KeyError(f"{name}: no level {level} in {heights}")
                a = np.take(a, int(hit[0]), axis=hd[0])
            a = a.reshape(-1, *a.shape[-2:])[0]
            fields[k] = a
            if VARS[k][1] == "avg" and np.isnan(start):
                bounds = f.variables.get(f"{dims[0]}_bounds")
                if bounds is not None:
                    start = float(np.asarray(bounds[:])[0, 0])
    return fields, start, lat, lon


_local = threading.local()
_nc_lock = threading.Lock()     # the netCDF C library is not thread-safe


def _session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def resolve(run: pd.Timestamp, lead: int, s: dict) -> dict[str, str]:
    """Variable names read from the file itself, for files that break the naming rules."""
    r = _session().get(url(s["url"], run, lead) + "/dataset.xml", timeout=120)
    r.raise_for_status()
    have = set(re.findall(r'<grid name="([^"]+)"', r.text))
    out = {}
    for k, (names, kind, _) in VARS.items():
        for base in dict.fromkeys(names):
            if kind == "avg":
                hit = sorted(n for n in have if n.startswith(base + "_") and n.endswith("_Hour_Average"))
            else:
                hit = [base] if base in have else []
            if hit:
                out[k] = hit[0]
                break
    return out


def fetch(run: pd.Timestamp, lead: int, s: dict, retries: int = 6):
    """('ok', fields, start, lat, lon), ('missing',) if the file is not archived, or ('failed', msg)."""
    n, so, w, e = s["box"]
    box = [("north", n), ("south", so), ("west", w), ("east", e), ("accept", "netcdf3")]
    names, resolved, msg = names_for(run, lead), False, ""
    for attempt in range(retries):
        try:
            r = _session().get(url(s["url"], run, lead), params=[("var", v) for v in names.values()] + box,
                               timeout=300)
            if r.status_code == 404:
                return ("missing",)
            if r.status_code == 400:
                if resolved:
                    return ("failed", r.text[:200])
                names, resolved = resolve(run, lead, s), True
                continue
            r.raise_for_status()
            with _nc_lock:
                return ("ok", *parse(r.content, names))
        except Exception as exc:        # timeouts and truncated answers happen on a public server
            msg = str(exc)[:200]
            time.sleep(min(10 * 2 ** attempt, 300))
    return ("failed", msg)


def store_dir(store: str = "main") -> Path:
    return config.data_dir("raw", "ncar_gfs" if store == "main" else f"ncar_gfs_{store}")


def day_path(day: pd.Timestamp, store: str = "main") -> Path:
    return store_dir(store) / f"{day:%Y}" / f"{day:%Y%m%d}.h5"


def download_day(day: pd.Timestamp, s: dict, pool: ThreadPoolExecutor) -> dict:
    leads = s["leads"]
    jobs = [(ri, li, day + pd.Timedelta(hours=h), lead)
            for ri, h in enumerate(RUN_HOURS) for li, lead in enumerate(leads)
            if s["min_lead_h"][h] <= lead <= s["max_lead_h"][h]]
    res = list(pool.map(lambda j: fetch(j[2], j[3], s), jobs))
    count = {k: sum(r[0] == k for r in res) for k in ("ok", "missing", "failed")}
    if count["failed"] or not count["ok"]:
        fails = [f"{j[2]:%H}z f{j[3]:03d}: {r[1]}" for j, r in zip(jobs, res) if r[0] == "failed"][:3]
        return {**count, "written": False, "errors": fails}
    first = next(r for r in res if r[0] == "ok")
    lat, lon = first[3], first[4]
    shape = (len(RUN_HOURS), len(leads), len(lat), len(lon))
    data = {k: np.full(shape, np.nan, dtype="float32") for k in VARS}
    status = np.zeros(shape[:2], dtype="int8")          # 0 not asked, 1 ok, 2 not archived
    start = np.full(shape[:2], np.nan, dtype="float32")
    for (ri, li, _, _), r in zip(jobs, res):
        if r[0] == "missing":
            status[ri, li] = 2
            continue
        status[ri, li] = 1
        start[ri, li] = r[2]
        for k, a in r[1].items():
            data[k][ri, li] = a
    out = day_path(day, s["store"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.attrs.update(lat=lat, lon=lon, leads=np.asarray(leads), run_hours=np.asarray(RUN_HOURS))
        f["status"], f["avg_start"] = status, start
        for k, a in data.items():
            f.create_dataset(k, data=a, chunks=(1, len(leads), len(lat), len(lon)),
                             compression="gzip", compression_opts=4, shuffle=True)
    tmp.replace(out)
    return {**count, "written": True}


def download(start: str, end: str, workers: int, store: str = "main") -> None:
    s = settings(store)
    days = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), freq="1D")
    with ThreadPoolExecutor(workers) as pool:
        for attempt in range(3):       # later passes retry the days that failed
            todo = [d for d in days if not day_path(d, store).exists()]
            print(f"pass {attempt + 1}: {len(days)} days, {len(todo)} to download, {workers} connections", flush=True)
            for d in todo:
                t0 = time.time()
                rep = download_day(d, s, pool)
                extra = f" {rep['errors']}" if rep.get("errors") else ""
                print(f"{d:%Y-%m-%d} ok {rep['ok']} missing {rep['missing']} failed {rep['failed']} "
                      f"{'written' if rep['written'] else 'NOT written'} {time.time() - t0:.0f}s{extra}", flush=True)
            if not todo:
                break


# ---------------------------------------------------------------- build


def deaverage(v: np.ndarray, start: np.ndarray, leads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Means over the last 3 h from GFS period averages over [start, lead].

    v has the lead on axis 0. A 6 h average at lead L and the 3 h average at
    L - 3 with the same start give the mean over the last 3 h by difference.
    When the L - 3 file is not archived the 6 h mean is kept as it is. Returns
    the means and the start of the window each one covers.
    """
    out = np.full_like(v, np.nan)
    covers = np.full(len(leads), np.nan)
    pos = {int(lead): i for i, lead in enumerate(leads)}
    for i, lead in enumerate(leads):
        s = start[i]
        span = lead - s
        if np.isnan(s) or not 0 < span <= 2 * STEP_H:      # a couple of archive files carry odd periods
            continue
        j = pos.get(int(lead - STEP_H))
        if span > STEP_H and j is not None and start[j] == s:
            out[i] = (v[i] * span - v[j] * (span - STEP_H)) / STEP_H
            covers[i] = lead - STEP_H
        else:
            out[i] = v[i]
            covers[i] = s
    return out, covers


def interp(x: np.ndarray, y: np.ndarray, xq: np.ndarray, max_gap: float, edge: float) -> np.ndarray:
    """Column-wise linear interpolation that leaves NaN across long gaps and far from the data."""
    out = np.full((len(xq), y.shape[1]), np.nan, dtype="float64")
    for c in range(y.shape[1]):
        ok = np.isfinite(y[:, c]) & np.isfinite(x)
        if not ok.any():
            continue
        order = np.argsort(x[ok])
        xs, ys = x[ok][order], y[ok, c][order]
        v = np.interp(xq, xs, ys)
        keep = (xq >= xs[0] - edge) & (xq <= xs[-1] + edge)
        if len(xs) > 1:
            k = np.clip(np.searchsorted(xs, xq), 1, len(xs) - 1)
            gap = xs[k] - xs[k - 1]
            inside = (xq > xs[0]) & (xq < xs[-1])
            keep &= ~(inside & (gap > max_gap))
        out[:, c] = np.where(keep, v, np.nan)
    return out


def clear_sky_mean(t0: pd.DatetimeIndex, hours: float, lat: float, lon: float, step_min: int = 10) -> np.ndarray:
    """Mean Haurwitz GHI over [t0, t0 + hours] for each t0 (UTC)."""
    n = int(hours * 60 / step_min)
    offs = pd.to_timedelta(np.arange(n) * step_min + step_min / 2, unit="min")
    ts = t0.repeat(n) + pd.TimedeltaIndex(np.tile(offs.to_numpy(), len(t0)))
    g = solar.ghi_clear(solar.position(ts, lat, lon)["elevation"].to_numpy())
    return g.reshape(len(t0), n).mean(axis=1)


def run_frame(run: pd.Timestamp, leads: np.ndarray, win: dict[str, np.ndarray], start: np.ndarray,
              lat: float, lon: float, windows: list[int], max_lead: int) -> pd.DataFrame:
    """Hourly features for one run from 9x9 windows at the native 3-hourly leads."""
    from pvf.data.gfs import _grid_stats

    hours = np.arange(0, max_lead + 1, dtype="float64")
    win = dict(win)
    win["ws10"] = np.hypot(win["u10"], win["v10"])
    cols = {}
    valid = run + pd.to_timedelta(hours, unit="h")
    cs_h = solar.ghi_clear(solar.position(pd.DatetimeIndex(valid), lat, lon)["elevation"].to_numpy())
    for k, a in win.items():
        kind = VARS[k][1] if k in VARS else "inst"
        if kind == "avg":
            a, covers = deaverage(a, start, leads)
            a = np.maximum(a, 0)                       # GRIB rounding leaves small negatives
            if k.endswith("cdc"):
                a = np.minimum(a, 100)
            mid = (covers + leads) / 2
        st = _grid_stats(a.astype("float64"), windows)
        names = list(st)
        y = np.column_stack([st[n] for n in names])
        if k == "dswrf":
            # interpolate the clear-sky index, not the flux, so the daily cycle is kept
            span = leads - covers
            cs = np.full(len(leads), np.nan)
            for w in np.unique(span[np.isfinite(span)]):
                m = span == w
                cs[m] = clear_sky_mean(run + pd.to_timedelta(leads[m] - w, unit="h"), float(w), lat, lon)
            with np.errstate(all="ignore"):
                kc = np.where(cs[:, None] >= 20, np.clip(y / cs[:, None], 0, 1.6), np.nan)
            kc_h = interp(mid, kc, hours, max_gap=np.inf, edge=np.inf)
            for i, n in enumerate(names):
                cols[f"dswrf_{n}"] = kc_h[:, i] * cs_h
                if not n.startswith("s"):
                    cols[f"dswrf_kc_{n}"] = kc_h[:, i]
            continue
        if kind == "avg":
            yh = interp(mid, y, hours, max_gap=2 * STEP_H, edge=STEP_H / 2)
        else:
            yh = interp(leads.astype("float64"), y, hours, max_gap=2 * STEP_H, edge=0)
        for i, n in enumerate(names):
            cols[f"{k}_{n}"] = yh[:, i]
    df = pd.DataFrame(cols).astype("float32")
    df.insert(0, "valid", valid)
    df.insert(0, "lead_h", hours)
    df.insert(0, "run", run)
    return df


def plant_window(lat_grid: np.ndarray, lon_grid: np.ndarray, lat: float, lon: float, half: int = 4):
    i = int(np.argmin(np.abs(lat_grid - lat)))
    j = int(np.argmin(np.abs(lon_grid - lon)))
    if not (half <= i < len(lat_grid) - half and half <= j < len(lon_grid) - half):
        raise ValueError(f"plant at {lat}, {lon} too close to the edge of the box")
    return slice(i - half, i + half + 1), slice(j - half, j + half + 1)


def build_all(plants: list[int], store: str = "main") -> dict[int, pd.DataFrame]:
    from pvf.data import targets

    s, cfg = settings(store), config.load()
    meta = targets.metadata()
    coords = {p: tuple(meta[str(p)]["coords"]) for p in plants}
    windows = cfg["gfs"]["windows"]
    files = sorted(store_dir(store).glob("*/*.h5"))
    if not files:
        raise FileNotFoundError("no NCAR GFS days, run: python -m pvf.data.ncar download")
    frames = {p: [] for p in plants}
    cells = None
    for path in files:
        day = pd.Timestamp(path.stem, tz="UTC")
        with h5py.File(path, "r") as f:
            leads = np.asarray(f.attrs["leads"])
            if cells is None:
                cells = {p: plant_window(f.attrs["lat"], f.attrs["lon"], *coords[p]) for p in plants}
            status, start = f["status"][:], f["avg_start"][:]
            data = {k: f[k][:] for k in VARS}
        for ri, h in enumerate(RUN_HOURS):
            got = status[ri] == 1
            if not got.any():
                continue
            run = day + pd.Timedelta(hours=h)
            for p in plants:
                si, sj = cells[p]
                win = {k: a[ri, got][:, si, sj] for k, a in data.items()}
                df = run_frame(run, leads[got], win, start[ri, got], *coords[p], windows, s["max_lead_h"][h])
                if store != "main":
                    df = df[df["lead_h"] > s["min_lead_h"][h]]
                frames[p].append(df)
    return {p: pd.concat(v, ignore_index=True).sort_values(["run", "lead_h"]).reset_index(drop=True)
            for p, v in frames.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--start")
    d.add_argument("--end")
    d.add_argument("--workers", type=int)
    d.add_argument("--store", default="main", choices=["main", "long"])
    st = sub.add_parser("status")
    st.add_argument("--store", default="main", choices=["main", "long"])
    a = ap.parse_args()
    s = settings(a.store)
    if a.cmd == "download":
        download(a.start or str(s["start"]), a.end or str(s["end"]), a.workers or int(s["workers"]), a.store)
    else:
        days = pd.date_range(str(s["start"]), str(s["end"]), freq="1D")
        have = sum(day_path(pd.Timestamp(x, tz="UTC"), a.store).exists() for x in days)
        print(f"{have}/{len(days)} days on disk ({a.store})")


if __name__ == "__main__":
    sys.exit(main())
