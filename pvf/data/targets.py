"""PV production targets.

The source is the 5 min history downloaded by pvf.data.pvoutput. PVOutput stamps
each record at the end of its interval, in the local time of the system. Some
loggers do not follow summer time, so we check the clock against solar noon.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pvf import config
from pvf.data import pvoutput, solar


def localize(idx: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    if tz == "UTC":
        return idx.tz_localize("UTC")
    # the autumn hour is ambiguous and the spring hour missing; drop both
    return idx.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")


def daily_offsets(p: pd.Series, local_dates: np.ndarray, lon: float) -> pd.DataFrame:
    """Per local day: production centroid minus solar noon (min) on the sunnier half of each month."""
    keep = p.to_numpy() > 0
    s, d = p[keep], local_dates[keep]
    g = s.groupby(d)
    t = g.apply(lambda x: np.average((x.index - x.index.normalize()).total_seconds() / 60, weights=x.values))
    noon = np.array([solar.solar_noon_utc_minutes(pd.Timestamp(x), lon) for x in t.index])
    df = pd.DataFrame({"off": t.values - noon, "e": g.sum().values}, index=pd.to_datetime(t.index))
    q = df.groupby(df.index.to_period("M"))["e"].transform(lambda x: x.quantile(0.5))
    return df[df["e"] >= q]


def noon_offset_minutes(p: pd.Series, lat: float, lon: float) -> float:
    return float(daily_offsets(p, p.index.date, lon)["off"].median())


def dst_switches(start, end) -> list[pd.Timestamp]:
    out = []
    for y in range(start.year, end.year + 1):
        for month in (3, 10):
            last = pd.Timestamp(y, month, 31)
            sw = last - pd.Timedelta(days=(last.dayofweek + 1) % 7)
            if start < sw < end:
                out.append(sw)
    return out


def switch_jumps(off: pd.DataFrame, switches, days: int = 30) -> dict:
    out = {}
    for sw in switches:
        w = off[(off.index > sw - pd.Timedelta(days=days)) & (off.index < sw + pd.Timedelta(days=days))]
        b, a = w.loc[w.index < sw, "off"], w.loc[w.index > sw, "off"]
        if len(a) > 5 and len(b) > 5:
            out[sw] = float(a.median() - b.median())
    return out


def fixed_offset_days(naive: pd.DatetimeIndex, power: pd.Series, lon: float) -> tuple[set, dict]:
    """Summer days logged on fixed UTC+1 instead of local summer time.

    Such loggers make the production centroid drop about 60 min when summer
    time starts and rise again when it ends. Each switch decides the half of
    the summer season next to it.
    """
    utc = localize(naive, "Europe/Madrid")
    ok = utc.notna()
    off = daily_offsets(pd.Series(power.to_numpy()[ok], index=utc[ok]), naive[ok].date, lon)
    sws = dst_switches(naive.min(), naive.max())
    jumps = switch_jumps(off, sws)
    flagged = set()
    first, last = naive.min().normalize(), naive.max().normalize()
    for sw, j in jumps.items():
        sig = -60 if sw.month == 3 else 60
        if abs(j - sig) >= abs(j):
            continue
        if sw.month == 3:
            stop = min(pd.Timestamp(sw.year, 7, 31), last)
            rng = pd.date_range(sw, stop)
        else:
            begin = max(pd.Timestamp(sw.year, 7, 1), first)
            rng = pd.date_range(begin, sw - pd.Timedelta(days=1))
            if sw.year == first.year and not any(s.month == 3 and s.year == sw.year for s in jumps):
                rng = pd.date_range(first, sw - pd.Timedelta(days=1))
        flagged.update(rng.date)
    return flagged, {str(k.date()): round(v) for k, v in jumps.items()}


def to_utc(naive: pd.DatetimeIndex, fixed_days: set) -> pd.DatetimeIndex:
    utc = localize(naive, "Europe/Madrid")
    if fixed_days:
        fix = pd.Index(naive.date).isin(list(fixed_days))
        utc = utc.where(~fix, naive.tz_localize("Etc/GMT-1").tz_convert("UTC"))
    return utc


def _ranges(days: list) -> list[str]:
    out, start, prev = [], None, None
    for d in days:
        if start is None:
            start = prev = d
        elif (d - prev).days == 1:
            prev = d
        else:
            out.append(f"{start}/{prev}")
            start = prev = d
    if start is not None:
        out.append(f"{start}/{prev}")
    return out


def resample(p5: pd.Series, freq: str, min_count: int) -> pd.Series:
    # records are interval-ending; shift to interval start before binning
    p = p5.copy()
    p.index = p.index - pd.Timedelta(minutes=5)
    g = p.resample(freq, label="left", closed="left")
    out = g.mean()
    return out.where(g.count() >= min_count)


def despike(p5: pd.Series, factor: float = 2.5) -> pd.Series:
    """Drop 5 min readings far above the plant's usual peak (logger glitches)."""
    ref = p5[p5 > 0].quantile(0.995)
    return p5.where(p5 <= factor * ref)


def fill_nights(s: pd.Series, lat: float, lon: float, step: pd.Timedelta, has_data: pd.Index) -> tuple[pd.Series, dict]:
    """Zero when the sun is down; some loggers only upload while producing."""
    el = solar.position(s.index + step / 2, lat, lon)["elevation"].to_numpy()
    covered = pd.Index(s.index.date).isin(has_data)
    gap = s.isna().to_numpy() & (el < 1) & covered
    noise = s.notna().to_numpy() & (el < -3) & (s.to_numpy() > 0)
    out = s.copy()
    out[gap | noise] = 0.0
    return out, {"filled_night": int(gap.sum()), "zeroed_night": int(noise.sum())}


def build(plant: int, meta: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    raw = pvoutput.read(plant)
    lat, lon = meta["coords"]
    nominal = float(meta["max_power"])
    report = {"plant": plant, "nominal_w": nominal, "first": str(raw.index.min()), "last": str(raw.index.max())}
    naive = raw["avg_power"].copy()
    naive.index = naive.index.tz_localize("UTC")
    report["noon_offset_min_if_utc"] = noon_offset_minutes(naive, lat, lon)
    local = raw["avg_power"].copy()
    local.index = localize(local.index, "Europe/Madrid")
    local = local[local.index.notna()]
    report["noon_offset_min_if_local"] = noon_offset_minutes(local, lat, lon)
    tz = "Europe/Madrid" if abs(report["noon_offset_min_if_local"]) < abs(report["noon_offset_min_if_utc"]) else "UTC"
    report["timezone"] = tz
    if tz == "Europe/Madrid":
        fixed, report["dst_jumps_min"] = fixed_offset_days(raw.index, raw["avg_power"], lon)
        report["fixed_utc1_days"] = len(fixed)
        report["fixed_utc1_ranges"] = _ranges(sorted(fixed))
        local = raw["avg_power"].copy()
        local.index = to_utc(raw.index, fixed)
        local = local[local.index.notna()]
        off = daily_offsets(local, pd.Index(local.index.tz_convert("Europe/Madrid").date).to_numpy(), lon)
        report["dst_jumps_after_min"] = {str(k.date()): round(v) for k, v in
                                        switch_jumps(off, dst_switches(raw.index.min(), raw.index.max())).items()}
    p5 = (local if tz == "Europe/Madrid" else naive).clip(lower=0)
    clean = despike(p5)
    report["spikes_removed"] = int(p5.notna().sum() - clean.notna().sum())
    days = pd.Index(pd.unique(clean.dropna().index.date))
    hourly = resample(clean, "1h", 8)
    # nameplate values in the metadata are sometimes well below what the plant delivers
    cap = max(nominal, float(hourly.quantile(0.999)))
    report["capacity_w"] = cap
    out = {}
    for name, freq, need in (("15min", "15min", 2), ("1h", "1h", 8)):
        s = resample(clean, freq, need)
        s, fill = fill_nights(s, lat, lon, pd.Timedelta(freq), days)
        s = s / cap
        out[name] = s.rename("p").to_frame()
        report.update({f"{k}_{name}": v for k, v in fill.items()})
        report[f"share_above_1.05_{name}"] = float((s > 1.05).mean())
        el = solar.position(s.index + pd.Timedelta(freq) / 2, lat, lon)["elevation"].to_numpy()
        report[f"missing_day_{name}"] = float(s[el > 5].isna().mean())
    return out, report


def path(plant: int, freq: str):
    return config.data_dir("interim", "targets", f"{plant}_{freq}.parquet")


def load(plant: int, freq: str) -> pd.Series:
    return pd.read_parquet(path(plant, freq))["p"]


def metadata() -> dict:
    """Nameplate power, coordinates and first day of data per plant."""
    return json.loads(config.load()["paths"]["plants"].read_text())


def main() -> None:
    meta = metadata()
    plants = [int(p) for p in sys.argv[1:]] or config.load()["plants"]
    reports = []
    for plant in plants:
        out, rep = build(plant, meta[str(plant)])
        for freq, df in out.items():
            dest = path(plant, freq)
            dest.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(dest)
        reports.append(rep)
        print(json.dumps(rep), flush=True)
    qc = config.data_dir("interim", "targets", "qc.json")
    qc.write_text(json.dumps(reports, indent=1))


if __name__ == "__main__":
    main()
