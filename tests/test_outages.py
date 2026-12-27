import numpy as np
import pandas as pd

from pvf.features import outages


def _gfs(days=20):
    runs = pd.date_range("2022-01-01", periods=days * 4, freq="6h", tz="UTC")
    rows = []
    for r in runs:
        for lead in range(0, 25):
            rows.append({"run": r, "lead_h": lead, "valid": r + pd.Timedelta(hours=lead),
                         "dswrf_c": 100.0 + lead, "dswrf_kc_m3": 0.5, "t2m_c": 280.0, "tcdc_m9": 40.0})
    return pd.DataFrame(rows)


def test_base_var_groups_statistics():
    assert outages.base_var("nwp_dswrf_kc_m9") == "dswrf"
    assert outages.base_var("dswrf_c") == "dswrf"
    assert outages.base_var("uswrf_toa_s3") == "uswrf_toa"


def test_mask_runs_only_inside_window_and_near_rate():
    g = _gfs()
    a, b = pd.Timestamp("2022-01-06", tz="UTC"), pd.Timestamp("2022-01-16", tz="UTC")
    m = outages.mask_runs(g, "runs30", a, b, seed=1)
    lost = m.groupby("run")["dswrf_c"].apply(lambda s: s.isna().all())
    assert not lost[(lost.index < a) | (lost.index >= b)].any()
    share = lost[(lost.index >= a) & (lost.index < b)].mean()
    assert 0.3 <= share < 0.6
    # same seed, same outages
    assert m.equals(outages.mask_runs(g, "runs30", a, b, seed=1))


def test_vars_scenario_drops_whole_variables():
    g = _gfs()
    a, b = pd.Timestamp("2022-01-06", tz="UTC"), pd.Timestamp("2022-01-16", tz="UTC")
    m = outages.mask_runs(g, "vars30", a, b, seed=2)
    hit = m[m[["dswrf_c", "dswrf_kc_m3", "t2m_c", "tcdc_m9"]].isna().any(axis=1)]
    assert len(hit)
    # both dswrf statistics go together, and a hit run keeps at least one variable
    assert (hit["dswrf_c"].isna() == hit["dswrf_kc_m3"].isna()).all()
    assert hit[["dswrf_c", "t2m_c", "tcdc_m9"]].notna().any(axis=1).all()


def test_prevrun_and_lag_fill_only_touch_the_test_block():
    idx = pd.date_range("2022-01-01", periods=96, freq="1h", tz="UTC")
    nwp = pd.DataFrame({"nwp_a": np.arange(96.0), "nwp_lead_h": 10.0}, index=idx)
    nwp.iloc[[5, 60, 61], 0] = np.nan
    older = pd.DataFrame({"nwp_a": -1.0, "nwp_lead_h": 16.0}, index=idx)
    where = np.asarray(idx >= idx[48])
    p = outages.prevrun_fill(nwp, older, where)
    assert np.isnan(p["nwp_a"].iloc[5]) and (p["nwp_a"].iloc[[60, 61]] == -1).all()
    assert (p["nwp_lead_h"].iloc[[60, 61]] == 16).all() and p["nwp_lead_h"].iloc[59] == 10
    lag = outages.lag_fill(nwp, pd.Timedelta("1h"), where)
    assert lag["nwp_a"].iloc[60] == 36 and np.isnan(lag["nwp_a"].iloc[5])


def test_score_reports_unfilled_cells():
    idx = pd.date_range("2022-01-01", periods=10, freq="1h", tz="UTC")
    clean = pd.DataFrame({"nwp_a": np.arange(10.0), "nwp_lead_h": 1.0}, index=idx)
    filled = clean.copy()
    filled.iloc[2, 0] = 2.5
    filled.iloc[3, 0] = np.nan
    lost = np.zeros((10, 1), bool)
    lost[[2, 3], 0] = True
    s = outages.score(filled, clean, lost, pd.Series({"nwp_a": 1.0}))
    assert s["filled"].iloc[0] == 0.5 and abs(s["nmse"].iloc[0] - 0.25) < 1e-9


def test_long_store_loses_the_same_runs():
    g = _gfs()
    long = g.assign(lead_h=g["lead_h"] + 30, valid=g["valid"] + pd.Timedelta(hours=30))
    a, b = pd.Timestamp("2022-01-06", tz="UTC"), pd.Timestamp("2022-01-16", tz="UTC")
    for scen in outages.SCENARIOS:
        m = outages.mask_runs(g, scen, a, b, seed=3)
        ml = outages.mask_runs(long, scen, a, b, seed=3, runs=g["run"].unique())
        cols = ["dswrf_c", "dswrf_kc_m3", "t2m_c", "tcdc_m9"]
        lost = m.groupby("run")[cols].apply(lambda x: x.isna().all())
        lost_l = ml.groupby("run")[cols].apply(lambda x: x.isna().all())
        assert lost.equals(lost_l)
