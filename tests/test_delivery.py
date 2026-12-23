"""Kaydedilen tahminler, model ve raporlar birbirini doğrulamalı."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import data
from src.evaluate import engine_folds, fixed_cuts
from src.features import FEATURE_SENSORS, make_features
from src.predict import predict_history

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODEL = ROOT / "models" / "fd001.joblib"
SAMPLE = ROOT / "data" / "ornek_motorlar.csv"


def test_scorecard_reproduces_each_model_from_saved_cuts():
    results = pd.read_csv(REPORTS / "validation.csv", index_col="model")
    cuts = pd.read_csv(REPORTS / "cuts.csv")
    assert list(cuts.unit) == list(range(1, 101))
    assert cuts.groupby("fold").size().to_dict() == dict.fromkeys(range(1, 6), 20)
    assert (cuts[["cycle", "rul"]] > 0).all().all()
    assert len(results) == 12 and results.index.is_unique
    assert list(cuts.columns[4:]) == list(results.index)
    assert set(results.index[results.cap.eq(125)]) == {
        "linear85_125",
        "rf_125",
        "xgb_125",
        "lstm_125",
    }
    for name, stats in results.iterrows():
        error = (cuts[name] - cuts.rul).to_numpy()
        assert np.isfinite(error).all()
        assert np.sqrt(np.mean(error**2)) == pytest.approx(stats.engine_rmse)
        assert np.mean(np.abs(error)) == pytest.approx(stats.engine_mae)
        assert (cuts[name] < 0).sum() == stats.negative


def test_published_model_matches_competition_and_final_report():
    results = pd.read_csv(REPORTS / "validation.csv", index_col="model")
    report = json.loads((REPORTS / "final.json").read_text())
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == report["model_sha256"]
    bundle = joblib.load(MODEL)
    assert results.engine_rmse.idxmin() == bundle["name"] == report["model"] == "rf"
    assert bundle["engine_rmse"] == pytest.approx(results.loc["rf", "engine_rmse"])
    assert bundle["inputs"] == "rolling" and bundle["cap"] is None
    final = pd.read_csv(REPORTS / "test_predictions.csv")
    assert list(final) == ["unit", "cycle", "prediction"]
    assert list(final.unit) == list(range(1, 101))
    assert len(final) == report["engines"] == 100
    assert final.cycle.sum() == report["rows"] == 13096
    assert final.cycle.min() == report["min_cycles"]
    assert final.cycle.max() == report["max_cycles"]
    assert np.isfinite(final.prediction).all() and (final.prediction >= 0).all()
    assert 0 <= report["mae"] <= report["rmse"]


def test_demo_uses_only_past_cycles_and_the_published_schema():
    sample = pd.read_csv(SAMPLE)
    assert list(sample) == ["unit", "cycle", *FEATURE_SENSORS]
    assert sample.unit.unique().tolist() == [1, 2, 3]
    model = joblib.load(MODEL)
    prefix = sample.loc[(sample.unit == 1) & (sample.cycle <= 134)]
    columns = make_features(prefix).columns
    assert len(columns) == 85 and list(columns) == list(model["pipeline"].feature_names_in_)
    prediction = predict_history(model, prefix).prediction
    assert prediction.iloc[-1] == pytest.approx(65.505673, abs=1e-5)
    complete = predict_history(model, sample)
    np.testing.assert_allclose(prediction, complete.loc[prefix.index, "prediction"])


@pytest.mark.skipif(not (data.RAW / "train_FD001.txt").is_file(), reason="Tam eğitim dosyası yok")
def test_validation_plan_and_offline_examples_match_the_training_data():
    df = data.add_rul(data.load_cycles("train"))
    sample = pd.read_csv(SAMPLE)
    pd.testing.assert_frame_equal(sample, df.loc[df.unit <= 3, sample.columns])
    cuts = pd.read_csv(REPORTS / "cuts.csv")
    for n, (_, valid) in enumerate(engine_folds(df), start=1):
        assert set(cuts.loc[cuts.fold == n, "unit"]) == set(df.iloc[valid].unit)
    expected = df.iloc[fixed_cuts(df)][["unit", "cycle", "rul"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(cuts[list(expected)], expected)
