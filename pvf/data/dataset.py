"""Model-ready data for one plant and one forecasting regime.

Two views of the same data:
  rows     one row per (issue time, lead) with tabular features, used by the
           tree and linear models and by the baselines;
  windows  per issue time, the past sequence plus the covariates over the
           horizon, used by the sequence models.
A row only uses what is known at its issue time: PV up to the last finished
interval, NWP from runs that were already out, and sun geometry.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pvf import config
from pvf.data import gfs as gfs_mod
from pvf.data import solar

GEO = ["sol_elev", "sol_az", "sol_cs", "cal_hsin", "cal_hcos", "cal_dsin", "cal_dcos"]
PAST = ["p", "kcs", "sol_cs", "sol_elev"]
META = ["plant", "issue", "target", "lead", "lead_h", "y"]


@dataclass(frozen=True)
class Regime:
    name: str
    kind: str
    step: pd.Timedelta
    horizon: int
    history: int
    issue_hour: int = 10
    run_hour: int = 0
    latency_h: float = 5.0

    @classmethod
    def get(cls, name: str) -> "Regime":
        r = config.regime(name)
        return cls(name=name, kind=r["kind"], step=pd.Timedelta(r["freq"]), horizon=int(r["horizon"]),
                   history=int(r["history"]), issue_hour=int(r.get("issue_hour_utc", 10)),
                   run_hour=int(r.get("run_hour_utc", 0)), latency_h=float(config.load()["gfs"]["latency_h"]))

    @property
    def freq(self) -> str:
        return {pd.Timedelta("1h"): "1h", pd.Timedelta("15min"): "15min"}[self.step]

    @property
    def per_hour(self) -> int:
        return int(pd.Timedelta("1h") / self.step)

    def runs(self, target: pd.DatetimeIndex) -> pd.DatetimeIndex:
        if self.kind == "intraday":
            return gfs_mod.intraday_run(target, self.latency_h, self.horizon * self.step / pd.Timedelta("1h"))
        return gfs_mod.dayahead_run(target, self.run_hour)


def nwp_grid(gfs: pd.DataFrame, grid: pd.DatetimeIndex, reg: Regime, fallback: bool = True) -> pd.DataFrame:
    """NWP at the middle of every interval of the grid, using the regime's run rule.

    With fallback, a value missing from the chosen run is taken from the run
    6 h older at the same valid time (it was out even earlier, so no leak).
    """
    run = reg.runs(grid)
    out = gfs_mod.at_valid_times(gfs, grid + reg.step / 2, run)
    out.index = grid
    if fallback:
        older = gfs_mod.at_valid_times(gfs, grid + reg.step / 2, run - pd.Timedelta(hours=6))
        older.index = grid
        miss = out.drop(columns="nwp_lead_h").isna().all(axis=1) & older.drop(columns="nwp_lead_h").notna().any(axis=1)
        out.loc[miss] = older.loc[miss]
    return out


def geometry(grid: pd.DatetimeIndex, lat: float, lon: float, step: pd.Timedelta) -> pd.DataFrame:
    g = solar.features(grid, lat, lon, step)
    return pd.DataFrame({
        "sol_elev": g["elevation"], "sol_az": g["azimuth"], "sol_cs": g["ghi_cs"] / 1000,
        "cal_hsin": g["hour_sin"], "cal_hcos": g["hour_cos"], "cal_dsin": g["doy_sin"], "cal_dcos": g["doy_cos"],
    }, index=grid).astype("float32")


def clear_sky_index(p: np.ndarray, cs: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(cs > 0.05, p / cs, np.nan)
    return np.clip(k, 0, 2)


class PlantData:
    """Aligned arrays on a regular grid plus the row and window builders."""

    def __init__(self, plant: int, p: pd.Series, nwp: pd.DataFrame, geo: pd.DataFrame, reg: Regime,
                 extra: pd.DataFrame | None = None):
        self.plant, self.reg = plant, reg
        self.grid = geo.index
        self.p = p.reindex(self.grid).to_numpy("float32")
        self.nwp = nwp.reindex(self.grid)
        self.geo = geo
        self.extra = extra.reindex(self.grid) if extra is not None else None
        self.kcs = clear_sky_index(self.p, geo["sol_cs"].to_numpy())
        self._rows = None

    @classmethod
    def load(cls, plant: int, regime: str, fallback: bool = True) -> "PlantData":
        from pvf.data import targets
        reg = Regime.get(regime)
        meta = targets.metadata()[str(plant)]
        lat, lon = meta["coords"]
        p = targets.load(plant, reg.freq)
        grid = pd.date_range(p.index.min().ceil("1D"), p.index.max().floor("1D"), freq=reg.step, inclusive="left")
        geo = geometry(grid, lat, lon, reg.step)
        nwp = nwp_grid(gfs_mod.load(plant), grid, reg, fallback)
        return cls(plant, p, nwp, geo, reg)

    def with_nwp(self, nwp: pd.DataFrame) -> "PlantData":
        p = pd.Series(self.p, index=self.grid)
        return PlantData(self.plant, p, nwp, self.geo, self.reg, self.extra)

    def with_extra(self, extra: pd.DataFrame) -> "PlantData":
        p = pd.Series(self.p, index=self.grid)
        return PlantData(self.plant, p, self.nwp, self.geo, self.reg, extra)

    # positions -------------------------------------------------------------
    def issue_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Positions of the issue times and of the first target of each."""
        g, r = self.grid, self.reg
        if r.kind == "intraday":
            pos = np.flatnonzero((g.minute == 0) & (np.arange(len(g)) >= r.history))
            pos = pos[pos + r.horizon <= len(g)]
            return pos, pos
        issue = np.flatnonzero((g.hour == r.issue_hour) & (g.minute == 0))
        first = issue + (24 - r.issue_hour) * r.per_hour
        ok = (issue >= r.history) & (first + r.horizon <= len(g))
        return issue[ok], first[ok]

    # rows ------------------------------------------------------------------
    def rows(self) -> pd.DataFrame:
        if self._rows is None:
            self._rows = self._build_rows()
        return self._rows

    def _build_rows(self) -> pd.DataFrame:
        r, H = self.reg, self.reg.horizon
        issue, first = self.issue_positions()
        n = len(issue)
        lead = np.tile(np.arange(1, H + 1), n)
        it = np.repeat(issue, H)
        tt = np.repeat(first, H) + lead - 1
        p, kcs, cs = self.p, self.kcs, self.geo["sol_cs"].to_numpy()

        def at(arr, pos):
            out = np.full(pos.shape, np.nan, dtype="float32")
            ok = (pos >= 0) & (pos < len(arr))
            out[ok] = arr[pos[ok]]
            return out

        last = it - 1
        hour_n = r.per_hour
        win = np.stack([at(p, last - k) for k in range(hour_n)], 1)
        wcs = np.stack([at(cs, last - k) for k in range(hour_n)], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            k_hour = np.where(np.nanmean(wcs, 1) > 0.05, np.nansum(win, 1) / np.nansum(wcs, 1), np.nan)
        day = 24 * hour_n
        same = tt - day if r.kind == "intraday" else tt - 2 * day
        cols = {
            "lag_p1": at(p, last), "lag_p2": at(p, last - 1), "lag_p3": at(p, last - 2),
            "lag_kcs1": at(kcs, last), "lag_kcs_h": np.clip(k_hour, 0, 2).astype("float32"),
            "lag_kcs_day": self._daily_kcs()[it],
            "lag_p_sameh": at(p, same), "lag_kcs_sameh": at(kcs, same),
        }
        if hour_n > 1:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN hours give NaN, as wanted
                cols["lag_p_hmean"] = np.nanmean(win, 1).astype("float32")
        cols["lag_dp"] = cols["lag_p1"] - cols["lag_p2"]
        out = pd.DataFrame({
            "plant": self.plant, "issue": self.grid[it], "target": self.grid[tt],
            "lead": lead.astype("int16"),
            "lead_h": ((self.grid[tt] + r.step - self.grid[it]) / pd.Timedelta("1h")).to_numpy("float32"),
            "y": p[tt],
        })
        feats = pd.concat([
            pd.DataFrame(cols),
            self.geo.iloc[tt].reset_index(drop=True),
            self.nwp.iloc[tt].reset_index(drop=True).astype("float32"),
        ] + ([self._extra_at(it, tt, lead)] if self.extra is not None else []), axis=1)
        return pd.concat([out, feats], axis=1)

    def _daily_kcs(self) -> np.ndarray:
        """Clear-sky index of the last full UTC day before each position."""
        s = pd.DataFrame({"p": self.p, "cs": self.geo["sol_cs"].to_numpy()}, index=self.grid)
        s = s[s["cs"] > 0.05].dropna()
        d = s.groupby(s.index.floor("1D")).sum()
        k = (d["p"] / d["cs"]).where(d["cs"] > 0).clip(0, 2)
        prev_day = self.grid.floor("1D") - pd.Timedelta(days=1)
        return k.reindex(prev_day).to_numpy("float32")

    def _extra_at(self, it: np.ndarray, tt: np.ndarray, lead: np.ndarray) -> pd.DataFrame:
        """Extra columns on the grid.

        sat_* are read at the last observed step, fut_* at the target, and
        adv_<h> (a nowcast for lead h made at that step) go to sat_adv_kcs.
        """
        cols, adv = {}, np.full(len(it), np.nan, "float32")
        for c in self.extra.columns:
            v = self.extra[c].to_numpy("float32")
            if c.startswith("adv_"):
                h = int(c.split("_")[1])
                adv = np.where(lead == h, v[it - 1], adv)
            else:
                cols[c] = v[it - 1] if c.startswith("sat_") else v[tt]
        if any(c.startswith("adv_") for c in self.extra.columns):
            cols["sat_adv_kcs"] = adv
        return pd.DataFrame(cols)

    # windows ---------------------------------------------------------------
    def future_matrix(self, nwp_cols: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
        nwp = self.nwp if nwp_cols is None else self.nwp[nwp_cols]
        m = pd.concat([self.geo, nwp], axis=1)
        return m.to_numpy("float32"), list(m.columns)

    def past_matrix(self) -> tuple[np.ndarray, list[str]]:
        m = np.stack([self.p, self.kcs, self.geo["sol_cs"].to_numpy(), self.geo["sol_elev"].to_numpy() / 90], 1)
        return m.astype("float32"), PAST

    def windows(self, issues: pd.DatetimeIndex, nwp_cols: list[str] | None = None, sat_steps: int = 4) -> dict:
        """Past (n, L, Fp), future (n, H, Ff), y and mask (n, H) for the given issue times.

        If satellite fields are attached (extra columns fld_*), also returns the
        last sat_steps fields before each issue as (n, sat_steps, g, g).
        """
        r = self.reg
        all_issue, all_first = self.issue_positions()
        lookup = pd.Series(np.arange(len(all_issue)), index=self.grid[all_issue])
        k = lookup.reindex(issues).to_numpy()
        if np.isnan(k).any():
            raise KeyError("issue times not on the regime's issue grid")
        k = k.astype(int)
        it, ft = all_issue[k], all_first[k]
        past, past_cols = self.past_matrix()
        fut, fut_cols = self.future_matrix(nwp_cols)
        pi = it[:, None] - np.arange(r.history, 0, -1)[None, :]
        ti = ft[:, None] + np.arange(r.horizon)[None, :]
        y = self.p[ti]
        mask = (self.geo["sol_elev"].to_numpy()[ti] > 0) & ~np.isnan(y)
        out = {"past": past[pi], "future": fut[ti], "y": y, "mask": mask, "past_cols": past_cols,
               "future_cols": fut_cols, "issue": self.grid[it], "target": self.grid.to_numpy()[ti]}
        fld = [c for c in (self.extra.columns if self.extra is not None else []) if c.startswith("fld_")]
        if fld:
            g = int(round(np.sqrt(len(fld))))
            f = self.extra[fld].to_numpy("float32")
            si = it[:, None] - np.arange(sat_steps, 0, -1)[None, :]
            out["fields"] = f[si].reshape(len(it), sat_steps, g, g)
        return out


def feature_columns(rows: pd.DataFrame, groups: tuple[str, ...] = ("lag_", "sol_", "cal_", "nwp_", "sat_")) -> list[str]:
    cols = [c for c in rows.columns if c.startswith(groups)]
    return cols + (["lead_h"] if "lead_h" in rows.columns else [])


def split(rows: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, val_days: int) -> dict[str, pd.DataFrame]:
    """Expanding-window split: train strictly before the test block, val = its tail."""
    train = rows[(rows["target"] < start) & (rows["issue"] < start)]
    val_start = start - pd.Timedelta(days=val_days)
    return {
        "fit": train[train["issue"] < val_start - pd.Timedelta(days=2)],
        "val": train[train["issue"] >= val_start],
        "test": rows[(rows["issue"] >= start) & (rows["issue"] < end)],
    }
