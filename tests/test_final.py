import hashlib
import json
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src import final_test
from src.features import FEATURE_SENSORS
from src.train import train


def test_last_score_matches_unit_even_when_rows_are_shuffled():
    predictions = pd.DataFrame({"prediction": [5, 12]}, index=[2, 1])
    labels = pd.Series([10, 5], index=[1, 2])
    result = final_test.score_last(predictions, labels)
    assert result == pytest.approx({"mae": 1, "rmse": 2**0.5})
    for wrong in ([1, 1], [1, 3]):
        with pytest.raises(ValueError):
            final_test.score_last(predictions, pd.Series([10, 5], index=wrong))


def test_final_is_cached_and_model_is_frozen(tmp_path, monkeypatch):
    # Sentetik dosyalar ile gerçek finali açmadan tüm yolu çalıştır.
    sensors = pd.DataFrame({name: np.ones(13096) for name in FEATURE_SENSORS})
    sensors["unit"] = np.repeat(range(1, 101), [131] * 96 + [130] * 4)
    sensors["cycle"] = sensors.groupby("unit").cumcount() + 1
    read_cycles = Mock(return_value=sensors)
    read_labels = Mock(return_value=pd.Series(42, index=range(1, 101)))
    monkeypatch.setattr(final_test, "load_cycles", read_cycles)
    monkeypatch.setattr(final_test, "load_test_rul", read_labels)

    reports = tmp_path / "reports"
    reports.mkdir()
    (tmp_path / "models").mkdir()
    path = tmp_path / "models" / "fd001.joblib"
    dummy = DummyRegressor().fit([[0]], [40])
    bundle = {"name": "mean", "inputs": "sensors", "engine_rmse": 12.0, "pipeline": dummy}
    joblib.dump(bundle, path)
    csv = reports / "validation.csv"
    csv.write_text("model,engine_rmse\nmean,12\nother,11\n")
    with pytest.raises(ValueError, match="uyuşmuyor"):
        final_test.evaluate_once(tmp_path)
    read_cycles.assert_not_called()
    csv.write_text("model,engine_rmse\nmean,12\nother,13\n")
    result = final_test.evaluate_once(tmp_path)
    assert result["mae"] == result["rmse"] == 2
    assert result["min_cycles"] == 130 and result["max_cycles"] == 131
    assert final_test.evaluate_once(tmp_path) == result
    assert list(pd.read_csv(reports / "test_predictions.csv")) == ["unit", "cycle", "prediction"]
    with pytest.raises(FileExistsError):
        train(tmp_path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="tekrarlanmadı"):
        final_test.evaluate_once(tmp_path)
    read_cycles.assert_called_once_with("test")
    read_labels.assert_called_once_with()


def test_second_process_uses_result_published_while_loading(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "validation.csv").write_text("model,engine_rmse\nmean,12\n")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "fd001.joblib").write_bytes(b"example")
    saved = {"model_sha256": hashlib.sha256(b"example").hexdigest(), "rmse": 2}

    def finish_other_process(_):
        (reports / "final.json").write_text(json.dumps(saved))
        return {"name": "mean", "engine_rmse": 12}

    monkeypatch.setattr(final_test.joblib, "load", finish_other_process)
    monkeypatch.setattr(final_test, "load_cycles", Mock(side_effect=AssertionError))
    monkeypatch.setattr(final_test, "load_test_rul", Mock(side_effect=AssertionError))
    assert final_test.evaluate_once(tmp_path) == saved
    assert not (reports / ".final.pending").exists()
