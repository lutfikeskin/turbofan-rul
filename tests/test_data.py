import pandas as pd
import pytest

from src import data
from src.data import COLUMNS, add_rul, last_cycles, load_cycles, load_test_rul


def toy():
    # 1. motor 3 döngü, 2. motor 2 döngü yaşıyor; satırlar bilerek karışık.
    return pd.DataFrame({"unit": [2, 1, 1, 2, 1], "cycle": [1, 3, 1, 2, 2]})


@pytest.mark.parametrize("split", ["train", "test"])
def test_load_cycles(split, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW", tmp_path)
    row = "  ".join(map(str, range(1, 27)))
    (tmp_path / f"{split}_FD001.txt").write_text(row + "  \n")
    result = load_cycles(split)
    assert list(result.columns) == COLUMNS
    assert result.iloc[0].tolist() == list(range(1, 27))


def test_load_test_rul(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW", tmp_path)
    (tmp_path / "RUL_FD001.txt").write_text(" 12 \n9\n3  \n")
    rul = load_test_rul()
    assert rul.name == "rul"
    assert rul.to_dict() == {1: 12, 2: 9, 3: 3}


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
