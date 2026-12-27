import numpy as np
import pandas as pd
import pytest

from pvf.data import dataset as ds
from pvf.data import gfs, solar, targets

from conftest import LAT, LON, synthetic_gfs


def test_solar_noon_and_elevation():
    noon = solar.solar_noon_utc_minutes(pd.Timestamp("2022-06-21"), 0.0)
    assert 710 < noon < 730
    t = pd.DatetimeIndex([pd.Timestamp("2022-06-21 12:00", tz="UTC")
                          + pd.Timedelta(minutes=solar.solar_noon_utc_minutes(pd.Timestamp("2022-06-21"), LON) - 720)])
    el = solar.position(t, LAT, LON)["elevation"].iloc[0]
    assert abs(el - (90 - LAT + 23.44)) < 1.0


@pytest.mark.parametrize("horizon,step", [(6, "1h"), (24, "15min")])
def test_intraday_run_is_out_before_issue(horizon, step):
    reg = ds.Regime("x", "intraday", pd.Timedelta(step), horizon, 24, latency_h=5)
    issues = pd.date_range("2022-01-01", periods=200, freq="1h", tz="UTC")
    for h in range(1, horizon + 1):
        target = issues + (h - 1) * reg.step
        run = reg.runs(target)
        assert ((run + pd.Timedelta(hours=5)) <= issues).all()


def test_dayahead_run_is_out_before_issue():
    reg = ds.Regime("x", "dayahead", pd.Timedelta("1h"), 24, 48, issue_hour=10, run_hour=0, latency_h=5)
    days = pd.date_range("2022-01-01", periods=30, freq="1D", tz="UTC")
    issue = days + pd.Timedelta(hours=10)
    for h in range(24):
        target = days + pd.Timedelta(days=1, hours=h)
        assert ((reg.runs(target) + pd.Timedelta(hours=5)) <= issue).all()


def test_nwp_interpolates_within_one_run():
    g = synthetic_gfs("2022-03-01", "2022-03-03")
    run = pd.Timestamp("2022-03-01 06:00", tz="UTC")
    valid = pd.DatetimeIndex([run + pd.Timedelta(hours=10, minutes=30)])
    out = gfs.at_valid_times(g, valid, pd.DatetimeIndex([run]))
    one = g[(g["run"] == run)].set_index("lead_h")["t2m_c"]
    assert np.isclose(out["nwp_t2m_c"].iloc[0], (one[10] + one[11]) / 2, atol=1e-3)
    assert out["nwp_lead_h"].iloc[0] == 10.5


def test_rows_only_use_the_past(plant1h):
    rows = plant1h.rows()
    p = pd.Series(plant1h.p, index=plant1h.grid)
    sample = rows.sample(500, random_state=0)
    assert (sample["target"] >= sample["issue"]).all()
    last = sample["issue"] - plant1h.reg.step
    assert np.allclose(sample["lag_p1"], p.reindex(last).to_numpy(), equal_nan=True)
    assert np.allclose(sample["y"], p.reindex(sample["target"]).to_numpy(), equal_nan=True)
    same = p.reindex(sample["target"] - pd.Timedelta("1D")).to_numpy()
    assert np.allclose(sample["lag_p_sameh"], same, equal_nan=True)
    assert ((sample["target"] - pd.Timedelta("1D")) < sample["issue"]).all()


def test_dayahead_rows(plant_da):
    rows = plant_da.rows()
    assert (rows["issue"].dt.hour == 10).all()
    assert ((rows["target"].dt.floor("1D") - rows["issue"].dt.floor("1D")) == pd.Timedelta("1D")).all()
    assert rows["lead_h"].min() == 15 and rows["lead_h"].max() == 38
    assert ((rows["target"] - pd.Timedelta("2D")) < rows["issue"]).all()


def test_windows_match_rows(plant1h):
    rows = plant1h.rows()
    issues = pd.DatetimeIndex(rows["issue"].unique()[100:110])
    w = plant1h.windows(issues)
    assert w["past"].shape == (10, plant1h.reg.history, 4)
    assert w["y"].shape == (10, plant1h.reg.horizon)
    sub = rows[rows["issue"].isin(issues)].sort_values(["issue", "lead"])
    assert np.allclose(w["y"].ravel(), sub["y"].to_numpy(), equal_nan=True)
    # the last past step is the interval right before the issue
    assert np.allclose(w["past"][:, -1, 0], sub.groupby("issue")["lag_p1"].first().to_numpy(), equal_nan=True)


def test_split_has_no_overlap(plant1h):
    rows = plant1h.rows()
    start, end = pd.Timestamp("2021-10-01", tz="UTC"), pd.Timestamp("2021-12-01", tz="UTC")
    sp = ds.split(rows, start, end, 30)
    assert sp["fit"]["target"].max() < sp["val"]["issue"].min()
    assert sp["val"]["target"].max() < start
    assert sp["test"]["issue"].min() >= start and sp["test"]["issue"].max() < end


def test_resample_interval_ending():
    idx = pd.date_range("2022-01-01 00:05", periods=24, freq="5min")
    p = pd.Series(np.r_[np.ones(12), 3 * np.ones(12)], index=idx)
    h = targets.resample(p, "1h", 8)
    assert list(h.round(6)) == [1.0, 3.0]
    assert h.index[0] == pd.Timestamp("2022-01-01 00:00")


def test_fixed_offset_logger_is_detected():
    days = pd.date_range("2021-01-01", "2022-12-31", freq="1D")
    t = pd.date_range(days[0], days[-1] + pd.Timedelta("1D"), freq="5min", inclusive="left", tz="UTC")
    el = solar.position(t, LAT, LON)["elevation"].to_numpy()
    p = pd.Series(np.clip(np.sin(np.radians(el)), 0, None) * 1000, index=t)
    # logger stuck on UTC+1 all year: local naive stamps are UTC + 1 h
    naive = (t + pd.Timedelta(hours=1)).tz_localize(None)
    fixed, jumps = targets.fixed_offset_days(naive, pd.Series(p.to_numpy(), index=naive), LON)
    assert all(abs(abs(v) - 60) < 15 for v in jumps.values())
    assert pd.Timestamp("2021-06-15").date() in fixed and pd.Timestamp("2022-09-15").date() in fixed
    assert pd.Timestamp("2021-12-15").date() not in fixed
