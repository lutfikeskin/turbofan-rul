import pandas as pd

from src.data import COLUMNS, add_rul, last_cycles, load_cycles, load_test_rul


def toy():
    # 1. motor 3 döngü, 2. motor 2 döngü yaşıyor; satırlar bilerek karışık.
    return pd.DataFrame({"unit": [2, 1, 1, 2, 1], "cycle": [1, 3, 1, 2, 2]})


def test_load_cycles():
    train, test = load_cycles("train"), load_cycles("test")
    assert train.shape == (20631, 26)
    assert test.shape == (13096, 26)
    assert list(train.columns) == COLUMNS
    assert train["unit"].nunique() == test["unit"].nunique() == 100


def test_load_test_rul():
    rul = load_test_rul()
    assert rul.name == "rul"
    assert list(rul.index) == list(range(1, 101))


def test_add_rul():
    df = toy()
    assert add_rul(df)["rul"].tolist() == [1, 0, 2, 0, 1]
    assert "rul" not in df.columns, "Girdi tablosu değişmemeli"


def test_add_rul_cap():
    assert add_rul(toy(), cap=1)["rul"].tolist() == [1, 0, 1, 0, 1]


def test_last_cycles():
    last = last_cycles(toy())
    assert last["unit"].tolist() == [1, 2]
    assert last["cycle"].tolist() == [3, 2]
