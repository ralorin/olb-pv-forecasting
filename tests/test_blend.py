import numpy as np
import pandas as pd
import pytest

from pvf import blend, config


def test_simplex_grid():
    g = blend.simplex(3)
    assert len(g) == 231 and np.allclose(g.sum(1), 1) and (g >= 0).all()
    assert len(blend.simplex(2)) == 21 and len(blend.simplex(1)) == 1


def test_combine_skips_missing_components():
    P = np.array([[1.0, 3.0], [np.nan, 3.0], [1.0, np.nan]])
    assert np.allclose(blend.combine(P, np.array([0.5, 0.5])), [2.0, 3.0, 1.0])
    # the only component available has zero weight, so we expect the plain mean
    assert np.allclose(blend.combine(P[2:], np.array([0.0, 1.0])), [1.0])


Z = {0.05: -1.645, 0.1: -1.282, 0.25: -0.674, 0.5: 0.0, 0.75: 0.674, 0.9: 1.282, 0.95: 1.645}


def _write(root, exp, model, seeds, good_at, rng, quantiles=False):
    """Two leads; the model is accurate at lead good_at and noisy at the other.
    With quantiles, each level is the forecast plus the matching normal quantile of its noise."""
    issues = pd.date_range("2022-01-01 10:00", periods=400, freq="1D", tz="UTC")
    truth = np.random.default_rng(42).uniform(0.2, 0.8, (2, 2, 200))   # same observations for every model
    for seed in seeds:
        parts = []
        for k, (split, sl) in enumerate((("val", slice(0, 200)), ("test", slice(200, 400)))):
            for lead in (1, 2):
                n = 200
                y = truth[k, lead - 1]
                # the accuracy is reversed in the test block, so weights taken from it would show
                good = (lead == good_at) == (split == "val")
                noise = 0.01 if good else 0.2
                d = pd.DataFrame({
                    "plant": 1, "issue": issues[sl], "target": issues[sl] + pd.Timedelta(hours=lead),
                    "lead": np.int16(lead), "lead_h": np.float32(lead), "y": y, "sol_elev": 30.0,
                    "split": split, "yhat": y + rng.normal(0, noise, n)})
                if quantiles:
                    for q, z in Z.items():
                        d[f"q{q:g}"] = d["yhat"] + z * noise
                parts.append(d)
        d = root / exp / "id1h" / model
        d.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_parquet(d / f"1_f0_s{seed}.parquet")


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "results_dir", lambda *p: tmp_path.joinpath(*map(str, p)))
    return tmp_path


def test_blend_picks_weights_on_validation(results):
    rng = np.random.default_rng(0)
    _write(results, "EA", "a", [0, 1], good_at=2, rng=rng)
    _write(results, "EB", "b", [0], good_at=1, rng=rng)    # deterministic: one seed on disk
    blend.run("id1h", "ab", ["EA/a", "EB/b"], ["f0", "f1"], [0, 1])
    w = pd.read_csv(results / "E9" / "id1h" / "ab" / "weights.csv").set_index("lead")
    assert w.loc[1, "EB/b"] > 0.9 and w.loc[2, "EA/a"] > 0.9
    for seed in (0, 1):
        out = pd.read_parquet(results / "E9" / "id1h" / "ab" / f"1_f0_s{seed}.parquet")
        assert set(out["split"]) == {"val", "test"}
        a = pd.read_parquet(results / "EA" / "id1h" / "a" / f"1_f0_s{seed}.parquet")
        m = out.merge(a, on=["split", "issue", "lead"], suffixes=("", "_a"))
        t = m[(m["split"] == "test") & (m["lead"] == 2)]
        assert np.allclose(t["yhat"], t["yhat_a"], atol=0.1 * t["yhat_a"].abs().max())
    assert not (results / "E9" / "id1h" / "ab" / "1_f1_s0.parquet").exists()   # f1 has no files


def test_blend_needs_validation_rows(results):
    rng = np.random.default_rng(1)
    _write(results, "EA", "a", [0], good_at=1, rng=rng)
    _write(results, "EB", "b", [0], good_at=2, rng=rng)
    f = results / "EB" / "id1h" / "b" / "1_f0_s0.parquet"
    d = pd.read_parquet(f)
    d[d["split"] == "test"].to_parquet(f)
    with pytest.raises(SystemExit):
        blend.run("id1h", "ab", ["EA/a", "EB/b"], ["f0"], [0])


def test_quantile_blend_uses_pinball_and_keeps_quantiles(results):
    rng = np.random.default_rng(2)
    _write(results, "EA", "a", [0], good_at=2, rng=rng, quantiles=True)
    _write(results, "EB", "b", [0], good_at=1, rng=rng, quantiles=True)
    _write(results, "EC", "c", [0], good_at=1, rng=rng)              # point only
    blend.run("id1h", "qab", ["EA/a", "EB/b"], ["f0"], [0])
    w = pd.read_csv(results / "E9" / "id1h" / "qab" / "weights.csv").set_index("lead")
    assert w.loc[1, "EB/b"] > 0.9 and w.loc[2, "EA/a"] > 0.9
    out = pd.read_parquet(results / "E9" / "id1h" / "qab" / "1_f0_s0.parquet")
    Q = out[blend.QCOLS].to_numpy()
    assert (np.diff(Q, axis=1) >= -1e-12).all() and np.allclose(out["yhat"], out["q0.5"])
    # a component without quantiles turns the blend into a point blend
    blend.run("id1h", "ac", ["EA/a", "EC/c"], ["f0"], [0])
    out = pd.read_parquet(results / "E9" / "id1h" / "ac" / "1_f0_s0.parquet")
    assert not set(blend.QCOLS) & set(out.columns)


def test_online_blend_follows_the_block_and_is_causal(results):
    rng = np.random.default_rng(3)
    _write(results, "EA", "a", [0], good_at=2, rng=rng)
    _write(results, "EB", "b", [0], good_at=1, rng=rng)
    out = results / "E9" / "id1h"
    blend.run("id1h", "st", ["EA/a", "EB/b"], ["f0"], [0])
    blend.run("id1h", "on", ["EA/a", "EB/b"], ["f0"], [0], window=60)
    w = pd.read_csv(out / "on" / "weights.csv", parse_dates=["day"])
    first, last = w["day"].min(), w["day"].max()
    w0, w1 = (w[w["day"] == d].set_index("lead") for d in (first, last))
    # the first test day sees only the validation window: same weights as the static blend
    assert w0.loc[1, "EB/b"] > 0.9 and w0.loc[2, "EA/a"] > 0.9
    # a window later the weights follow the accuracy of the block, which is reversed
    assert w1.loc[1, "EA/a"] > 0.9 and w1.loc[2, "EB/b"] > 0.9
    st, on = (pd.read_parquet(out / n / "1_f0_s0.parquet") for n in ("st", "on"))
    assert np.allclose(st.loc[st["split"] == "val", "yhat"], on.loc[on["split"] == "val", "yhat"])
    # spoil model a after a cut: the weights up to the cut must not change
    cut = first + pd.Timedelta(days=100)
    f = results / "EA" / "id1h" / "a" / "1_f0_s0.parquet"
    d = pd.read_parquet(f)
    d.loc[d["target"] >= cut, "yhat"] += 5.0
    d.to_parquet(f)
    blend.run("id1h", "on2", ["EA/a", "EB/b"], ["f0"], [0], window=60)
    w2 = pd.read_csv(out / "on2" / "weights.csv", parse_dates=["day"])
    cols = ["EA/a", "EB/b"]
    assert np.allclose(w.loc[w["day"] <= cut, cols], w2.loc[w2["day"] <= cut, cols])
    assert w2[w2["day"] == last].set_index("lead").loc[1, "EB/b"] > 0.9


def test_row_loss_matches_the_metrics():
    rng = np.random.default_rng(4)
    n, grid = 50, blend.simplex(3)
    g = pd.DataFrame({"y": rng.uniform(0, 1, n)})
    col = {c: [f"{c}@{i}" for i in range(3)] for c in ["yhat"] + blend.QCOLS}
    for i in range(3):
        base = rng.uniform(0, 1, n)
        g[f"yhat@{i}"] = base
        for q, z in Z.items():
            g[f"q{q:g}@{i}"] = base + 0.1 * z
    from pvf.eval import metrics
    Q = np.stack([g[col[q]].to_numpy() for q in blend.QCOLS], 1)
    want = [metrics.pinball(g["y"].to_numpy(), Q @ w, blend.QUANTILES) for w in grid]
    assert np.allclose(blend.row_loss(g, col, True, grid).mean(0), want)
    sse = ((g[col["yhat"]].to_numpy() @ grid.T - g["y"].to_numpy()[:, None]) ** 2).sum(0)
    assert np.allclose(blend.row_loss(g, col, False, grid).sum(0), sse)


def test_reference_combinations(results):
    rng = np.random.default_rng(3)
    _write(results, "EA", "a", [0], good_at=2, rng=rng)
    _write(results, "EB", "b", [0], good_at=1, rng=rng)
    w = {}
    for m in ("equal", "select", "invmse", "ols"):
        blend.run("id1h", m, ["EA/a", "EB/b"], ["f0"], [0], method=m)
        w[m] = pd.read_csv(results / "E9" / "id1h" / m / "weights.csv").set_index("lead")
    assert np.allclose(w["equal"][["EA/a", "EB/b"]], 0.5)
    assert w["select"].loc[1, "EB/b"] == 1 and w["select"].loc[2, "EA/a"] == 1
    assert w["invmse"].loc[1, "EB/b"] > 0.99 and np.allclose(w["invmse"][["EA/a", "EB/b"]].sum(1), 1)
    o = w["ols"].loc[1]
    assert abs(o["EB/b"] - 1) < 0.05 and abs(o["EA/a"]) < 0.05 and abs(o["intercept"]) < 0.05
    out = pd.read_parquet(results / "E9" / "id1h" / "ols" / "1_f0_s0.parquet")
    assert (out["yhat"] >= 0).all() and set(out["split"]) == {"val", "test"}
    with pytest.raises(SystemExit):
        blend.run("id1h", "bad", ["EA/a", "EB/b"], ["f0"], [0], window=30, method="ols")


def test_component_keeps_only_the_plant_of_the_file(results):
    # a model trained on every plant saves the validation rows of all of them in each file
    _write(results, "EA", "a", [0], good_at=1, rng=np.random.default_rng(0))
    f = results / "EA" / "id1h" / "a" / "1_f0_s0.parquet"
    own = pd.read_parquet(f)
    other = own[own["split"] == "val"].assign(plant=2)
    pd.concat([own, other], ignore_index=True).to_parquet(f)
    d = blend.component("EA", "id1h", "a", "f0", [0])
    assert set(d["plant"]) == {1} and len(d) == len(own)
