import pandas as pd

from pvf import report


def test_common_cells_drops_cells_only_some_models_have():
    rows = [("id15", "lgbm", 1, "f0"), ("id15", "lgbm", 1, "f1"),
            ("id15", "chronos2", 1, "f0"), ("id15", "chronos2", 1, "f1"), ("id15", "chronos2", 2, "f1"),
            ("da", "lgbm", 2, "f1")]          # da has one model only: all its cells stay
    df = pd.DataFrame(rows, columns=["regime", "model", "plant", "fold"])
    keep = report.common_cells(df, "test")
    assert keep.tolist() == [True, True, True, True, False, True]
