import pandas as pd
import pytest

from src.evaluate import engine_folds, score


def test_score():
    result = score([10, 20], [13, 16])
    assert result["mae"] == pytest.approx(3.5)
    assert result["rmse"] == pytest.approx(12.5**0.5)


def test_engine_folds():
    df = pd.DataFrame({"unit": [u for u in range(10) for _ in range(4)]}, index=range(100, 140))
    folds = engine_folds(df, n_splits=5)
    assert len(folds) == 5
    seen = []
    for train_idx, val_idx in folds:
        train_units = set(df.iloc[train_idx]["unit"])
        val_units = set(df.iloc[val_idx]["unit"])
        assert not train_units & val_units, "Aynı motor iki tarafta birden var"
        seen += list(val_idx)
    assert sorted(seen) == list(range(len(df))), "Her satır tam bir kez validation olmalı"
