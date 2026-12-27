"""Sun geometry and a clear-sky reference for PV power.

NOAA approximations (about 0.5 deg error) are enough for day/night masks and a
clear-sky index; they avoid a pvlib dependency in the tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _gamma(ts: pd.DatetimeIndex) -> np.ndarray:
    ts = ts.tz_convert("UTC") if ts.tz is not None else ts
    doy = ts.dayofyear.to_numpy()
    hour = (ts.hour + ts.minute / 60 + ts.second / 3600).to_numpy()
    return 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)


def _eqtime_decl(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    return eqt, decl


def position(ts: pd.DatetimeIndex, lat: float, lon: float) -> pd.DataFrame:
    """Elevation and azimuth in degrees for UTC timestamps."""
    ts = ts.tz_convert("UTC") if ts.tz is not None else ts
    eqt, decl = _eqtime_decl(_gamma(ts))
    minutes = (ts.hour * 60 + ts.minute + ts.second / 60).to_numpy()
    ha = np.radians((minutes + eqt + 4 * lon) / 4 - 180)
    phi = np.radians(lat)
    cosz = np.clip(np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha), -1, 1)
    zen = np.arccos(cosz)
    sinz = np.maximum(np.sin(zen), 1e-9)
    cos_az = np.clip((np.sin(decl) - np.sin(phi) * cosz) / (np.cos(phi) * sinz), -1, 1)
    az = np.degrees(np.arccos(cos_az))
    az = np.where(ha > 0, 360 - az, az)
    return pd.DataFrame({"elevation": 90 - np.degrees(zen), "azimuth": az}, index=ts)


def solar_noon_utc_minutes(day: pd.Timestamp, lon: float) -> float:
    eqt, _ = _eqtime_decl(_gamma(pd.DatetimeIndex([day.normalize() + pd.Timedelta(hours=12)])))
    return float(720 - 4 * lon - eqt[0])


def ghi_clear(elevation_deg: np.ndarray) -> np.ndarray:
    """Haurwitz clear-sky GHI in W/m2."""
    cosz = np.sin(np.radians(np.asarray(elevation_deg, dtype=float)))
    with np.errstate(divide="ignore", over="ignore"):
        g = 1098 * cosz * np.exp(-0.057 / cosz)
    return np.where(cosz > 0.01, g, 0.0)


def features(ts: pd.DatetimeIndex, lat: float, lon: float, step: pd.Timedelta) -> pd.DataFrame:
    """Geometry at the middle of each interval [ts, ts + step)."""
    pos = position(ts + step / 2, lat, lon)
    pos.index = ts
    pos["ghi_cs"] = ghi_clear(pos["elevation"].to_numpy())
    pos["hour_sin"] = np.sin(2 * np.pi * (ts.hour + ts.minute / 60) / 24)
    pos["hour_cos"] = np.cos(2 * np.pi * (ts.hour + ts.minute / 60) / 24)
    pos["doy_sin"] = np.sin(2 * np.pi * ts.dayofyear / 365.25)
    pos["doy_cos"] = np.cos(2 * np.pi * ts.dayofyear / 365.25)
    return pos


def fit_clear_sky_scale(p: pd.Series, ghi_cs: pd.Series, elevation: pd.Series, q: float = 0.98) -> float:
    """Capacity-normalised power per kW/m2 of clear-sky GHI on clear moments."""
    m = (elevation > 15) & (ghi_cs > 200) & p.notna()
    if m.sum() < 50:
        return 1.0
    return float(np.quantile(p[m] / (ghi_cs[m] / 1000), q))
