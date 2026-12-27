import numpy as np
import pandas as pd

from pvf.data import ncar


def test_names_follow_upgrade_and_period():
    old = ncar.names_for(pd.Timestamp("2020-08-05 00:00", tz="UTC"), 3)
    new = ncar.names_for(pd.Timestamp("2022-08-05 00:00", tz="UTC"), 6)
    assert old["lcdc"] == "Total_cloud_cover_low_cloud_3_Hour_Average"
    assert new["lcdc"] == "Low_cloud_cover_low_cloud_6_Hour_Average"
    assert new["t2m"] == "Temperature_height_above_ground"
    f000 = ncar.names_for(pd.Timestamp("2022-08-05 00:00", tz="UTC"), 0)
    assert "dswrf" not in f000 and "cdcc" not in f000 and "t2m" in f000


def test_deaverage_recovers_three_hour_means():
    b = np.array([100.0, 300.0, 500.0, 200.0])          # true means over 0-3, 3-6, 6-9, 9-12
    leads = np.array([0, 3, 6, 9, 12])
    v = np.array([np.nan, b[0], (b[0] + b[1]) / 2, b[2], (b[2] + b[3]) / 2])
    start = np.array([np.nan, 0, 0, 6, 6])
    out, covers = ncar.deaverage(v[:, None, None], start, leads)
    assert np.isnan(out[0, 0, 0]) and np.isnan(covers[0])
    np.testing.assert_allclose(out[1:, 0, 0], b)
    np.testing.assert_allclose(covers[1:], leads[1:] - 3)


def test_deaverage_keeps_the_long_mean_when_a_file_is_missing():
    leads = np.array([0, 6, 9])                     # f003 not archived
    v = np.array([[[np.nan]], [[2.0]], [[5.0]]])
    out, covers = ncar.deaverage(v, np.array([np.nan, 0.0, 6.0]), leads)
    assert out[1, 0, 0] == 2.0 and covers[1] == 0      # mean over 0-6 h
    assert out[2, 0, 0] == 5.0 and covers[2] == 6


def test_interp_keeps_gaps_and_edges():
    x = np.array([0.0, 3.0, 6.0, 18.0])
    y = np.array([[0.0], [3.0], [6.0], [18.0]])
    xq = np.arange(0, 21, dtype=float)
    out = ncar.interp(x, y, xq, max_gap=6, edge=0)[:, 0]
    np.testing.assert_allclose(out[:7], np.arange(7))
    assert np.isnan(out[7:18]).all() and out[18] == 18 and np.isnan(out[19:]).all()
    out = ncar.interp(x, y, xq, max_gap=np.inf, edge=np.inf)[:, 0]
    assert np.isfinite(out).all()


def test_clear_sky_mean_is_plausible():
    t0 = pd.DatetimeIndex(["2022-06-21 10:30", "2022-06-21 22:00"], tz="UTC")
    cs = ncar.clear_sky_mean(t0, 3, 40.4, -3.7)
    assert 850 < cs[0] < 1050 and cs[1] == 0


def _window(leads, rng):
    n = len(leads)
    win = {}
    for k, (_, kind, _) in ncar.VARS.items():
        a = rng.uniform(0.2, 1.0, (n, 9, 9)).astype("float32")
        if kind == "avg":
            a[leads == 0] = np.nan
        win[k] = a
    win["dswrf"] *= 800
    return win


def test_run_frame_is_hourly_and_follows_the_sun():
    rng = np.random.default_rng(0)
    leads = np.arange(0, 25, 3)
    start = np.where(leads == 0, np.nan, (leads - 1) // 6 * 6).astype(float)
    run = pd.Timestamp("2022-06-21 06:00", tz="UTC")
    df = ncar.run_frame(run, leads, _window(leads, rng), start, 40.4, -3.7, [3, 9], 24)
    assert len(df) == 25 and (df["valid"] - df["run"] == pd.to_timedelta(df["lead_h"], unit="h")).all()
    assert {"dswrf_c", "dswrf_kc_m9", "tcdc_s9", "t2m_c", "ws10_m3"} <= set(df.columns)
    night = df["valid"].dt.hour.isin([21, 22, 23, 0, 1, 2, 3])
    assert (df.loc[night, "dswrf_c"] == 0).all() and (df.loc[~night & (df["valid"].dt.hour == 12), "dswrf_c"] > 0).all()
    assert df[["t2m_c", "tcdc_m3", "dswrf_kc_c"]].notna().all().all()
    assert (df.filter(like="cdc_").min() >= 0).all() and (df["tcdc_c"] <= 100).all()


def test_run_frame_survives_a_missing_file():
    rng = np.random.default_rng(1)
    leads = np.array([0, 3, 9, 12, 15, 18, 21, 24])           # f006 not archived
    start = np.where(leads == 0, np.nan, (leads - 1) // 6 * 6).astype(float)
    run = pd.Timestamp("2022-06-21 06:00", tz="UTC")
    df = ncar.run_frame(run, leads, _window(leads, rng), start, 40.4, -3.7, [3, 9], 24)
    assert df[["tcdc_c", "dswrf_c", "t2m_c"]].notna().all().all()


def test_plant_window_rejects_edges():
    lat = np.arange(44.75, 35.49, -0.25)
    lon = np.arange(-9.75, 3.76, 0.25)
    si, sj = ncar.plant_window(lat, lon, 41.27, -3.47)
    assert si.stop - si.start == 9 and sj.stop - sj.start == 9
    try:
        ncar.plant_window(lat, lon, 44.7, -3.47)
    except ValueError:
        pass
    else:
        raise AssertionError("edge plant accepted")


def test_deaverage_drops_impossible_periods():
    leads = np.array([3, 24])
    out, covers = ncar.deaverage(np.ones((2, 1, 1)), np.array([6.0, 24.0]), leads)
    assert np.isnan(out).all() and np.isnan(covers).all()
