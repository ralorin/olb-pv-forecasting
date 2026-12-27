import numpy as np
import pandas as pd
import pytest

from pvf.data import dataset as ds
from pvf.eval import conformal, metrics, stats
from pvf.models import baselines
from pvf.models.base import Fold, finish


def _fold(data, start="2021-11-01", end="2022-01-15", features=None):
    rows = data.rows()
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    sp = ds.split(rows, s, e, 30)
    return Fold("t", s, e, data.reg, sp["fit"], sp["val"], sp["test"],
                features or ds.feature_columns(rows), 0, {data.plant: data}, 2)


def test_smart_persistence_is_exact_under_constant_clear_sky_index(plant1h):
    p = 0.6 * plant1h.geo["sol_cs"]
    d = ds.PlantData(1, p, plant1h.nwp, plant1h.geo, plant1h.reg)
    f = _fold(d)
    t = f.test[f.test["sol_elev"] > 10]
    pred = baselines.SmartPersistence().predict(t, f)
    assert np.nanmax(np.abs(pred - t["y"].to_numpy())) < 1e-4


def test_baselines_run_and_cliper_sits_between(plant1h):
    f = _fold(plant1h)
    t = f.test[f.test["sol_elev"] > 5]
    res = {}
    for m in (baselines.Persistence(), baselines.SmartPersistence(), baselines.Climatology(), baselines.Cliper()):
        pred = finish(m.fit(f).predict(t, f), t)
        res[type(m).__name__] = metrics.point(t["y"].to_numpy(), pred)["nrmse"]
    assert res["Cliper"] <= max(res["SmartPersistence"], res["Climatology"]) + 1e-9
    assert res["SmartPersistence"] < res["Persistence"]


def test_lgbm_beats_smart_persistence(plant1h):
    pytest.importorskip("lightgbm")
    from pvf.models.tabular import LGBM
    f = _fold(plant1h)
    t = f.test[f.test["sol_elev"] > 5]
    m = LGBM(n_estimators=300).fit(f)
    pred = finish(m.predict(t, f), t)
    sp = baselines.SmartPersistence().predict(t, f)
    assert metrics.point(t["y"].to_numpy(), pred)["nrmse"] < metrics.point(t["y"].to_numpy(), sp)["nrmse"]


def test_lgbm_on_clear_sky_index(plant1h):
    pytest.importorskip("lightgbm")
    from pvf.models.tabular import LGBM
    # a constant index is a constant target: the kcs model is exact, scaled back by the clear-sky curve
    d = ds.PlantData(1, 0.6 * plant1h.geo["sol_cs"], plant1h.nwp, plant1h.geo, plant1h.reg)
    f = _fold(d)
    t = f.test[f.test["sol_elev"] > 10]
    pred = LGBM(target="kcs", n_estimators=50).fit(f).predict(t, f)
    assert np.nanmax(np.abs(pred - t["y"].to_numpy())) < 1e-3
    f = _fold(plant1h)
    t = f.test[f.test["sol_elev"] > 5]
    pred = finish(LGBM(target="kcs", n_estimators=300).fit(f).predict(t, f), t)
    sp = baselines.SmartPersistence().predict(t, f)
    assert metrics.point(t["y"].to_numpy(), pred)["nrmse"] < metrics.point(t["y"].to_numpy(), sp)["nrmse"]


def test_mlp_picks_alpha_on_validation(plant1h):
    from pvf.models.tabular import Sk
    f = _fold(plant1h)
    t = f.test[f.test["sol_elev"] > 5]
    m = Sk("mlp", max_iter=100).fit(f)
    assert m.chosen["alpha"] in Sk.GRID["mlp"]["alpha"]
    assert Sk("mlp", alpha=1.0, max_iter=50).fit(f).chosen is None  # fixed by the caller, no search
    pred = finish(m.predict(t, f), t)
    sp = baselines.SmartPersistence().predict(t, f)
    assert metrics.point(t["y"].to_numpy(), pred)["nrmse"] < metrics.point(t["y"].to_numpy(), sp)["nrmse"]


def test_seq_model_runs(plant1h):
    pytest.importorskip("torch")
    from pvf.models.deep import Seq
    f = _fold(plant1h)
    m = Seq(conv=True, epochs=2).fit(f)
    pred = m.predict(f.test, f)
    assert pred.shape == (len(f.test),) and np.isfinite(pred).mean() > 0.95


def test_dm_and_holm():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 0.2, 500)
    r_same = stats.dm_test(a, a + rng.normal(0, 1e-3, 500))
    r_better = stats.dm_test(a * 0.8, a, h=3)
    assert r_same["p"] > 0.01 and r_better["p"] < 1e-6 and r_better["dm"] < 0
    adj = stats.holm(np.array([0.01, 0.04, np.nan, 0.03]))
    assert np.isclose(adj[0], 0.03) and np.isclose(adj[3], 0.06) and np.isclose(adj[1], 0.06) and np.isnan(adj[2])


def test_conformal_reaches_coverage():
    rng = np.random.default_rng(1)
    y_cal, y = rng.normal(size=2000), rng.normal(size=5000)
    lo, hi = conformal.cqr(np.full(2000, -0.5), np.full(2000, 0.5), y_cal, np.full(5000, -0.5), np.full(5000, 0.5), 0.1)
    cov = metrics.interval(y, lo, hi, 0.1)["picp"]
    assert 0.88 < cov < 0.92
    lo, hi = conformal.residual_interval(np.zeros(2000), y_cal, np.zeros(5000), 0.2,
                                         np.arange(2000) % 2, np.arange(5000) % 2)
    assert 0.77 < metrics.interval(y, lo, hi, 0.2)["picp"] < 0.83


def test_imputers_beat_doing_nothing(plant1h):
    from pvf.features import imputation
    nwp = plant1h.nwp
    train, test = nwp.iloc[:5000], nwp.iloc[5000:7000]
    for name in ("mean", "interp", "knn"):
        s = imputation.score(imputation.make(name), train, test)
        assert s["nmse"].notna().all()
    interp = imputation.score(imputation.make("interp"), train, test)["nmse"].mean()
    mean = imputation.score(imputation.make("mean"), train, test)["nmse"].mean()
    assert interp < mean


def test_cams_motion_recovers_shift():
    from pvf.data import cams
    rng = np.random.default_rng(0)
    big = rng.random((13, 13))
    prev = big[2:11, 2:11]
    cur = big[1:10, 3:12]   # content moved one cell down and one cell left
    assert cams.motion(prev, cur) == (1.0, -1.0)


def test_online_conformal_fixes_a_too_narrow_band():
    rng = np.random.default_rng(2)
    n = 6000
    issue = np.arange(n).astype("datetime64[h]")
    y = rng.normal(size=n)
    lo, hi = np.full(n, -0.3), np.full(n, 0.3)
    a, b = conformal.online(lo, hi, y, issue, issue + np.timedelta64(1, "h"), 0.1, gamma=0.02)
    late = slice(n // 2, None)
    assert metrics.interval(y[late], lo[late], hi[late], 0.1)["picp"] < 0.3
    assert 0.86 < metrics.interval(y[late], a[late], b[late], 0.1)["picp"] < 0.94
