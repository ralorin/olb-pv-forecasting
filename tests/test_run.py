from pvf import run


def test_all_means_every_feature_in_e3_and_every_plant_in_e8(monkeypatch):
    calls = []
    monkeypatch.setattr(run, "run_pooled", lambda task, *a: calls.append(task.exp))
    monkeypatch.setattr(run, "plant_data", lambda *a: (_ for _ in ()).throw(LookupError))
    monkeypatch.setattr(run.Task, "out", lambda *a: run.Path("does/not/exist"))
    run.run_one(run.Task("E8", "id1h", "lgbm", "all"))
    try:
        run.run_one(run.Task("E3", "id1h", "lgbm", "all"))   # goes on to the per-plant path
    except LookupError:
        calls.append("per plant")
    assert calls == ["E8", "per plant"]
