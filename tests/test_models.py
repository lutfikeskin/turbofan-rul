import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import make_pipeline

from src.data import add_rul
from src.evaluate import engine_folds, fixed_cuts, out_of_fold, score
from src.features import FEATURE_SENSORS, make_features, make_windows, model_inputs
from src.lstm import LSTMRegressor, WindowScaler
from src.predict import check_history, predict_history, predict_last
from src.train import Candidate, compare, fit_winner


def history():
    rows = [(unit, cycle) for unit in range(1, 6) for cycle in range(1, unit + 3)]
    df = pd.DataFrame(rows, columns=["unit", "cycle"])
    for name in FEATURE_SENSORS:
        df[name] = df["unit"] * 10 + df["cycle"]
    return df


def test_same_cuts_regardless_of_input_order_or_index():
    df = add_rul(history())
    shuffled = df.sample(frac=1, random_state=9)
    shuffled.index = [8] * len(df)
    a, b = df.iloc[fixed_cuts(df)], shuffled.iloc[fixed_cuts(shuffled)]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    assert a["unit"].tolist() == [1, 2, 3, 4, 5]
    assert (a["rul"] > 0).all()
    with pytest.raises(ValueError):
        fixed_cuts(df.iloc[[-1]])


def test_capping_affects_only_training_labels():
    df = add_rul(history())
    y = df["rul"].copy()
    folds = engine_folds(df)
    pred = out_of_fold(DummyRegressor(), df[["cycle"]], y, folds, cap=2)
    pd.testing.assert_series_equal(y, df["rul"])
    for train, valid in folds:
        np.testing.assert_allclose(pred[valid], y.iloc[train].clip(upper=2).mean())
    assert score(y, pred)["rmse"] > score(y.clip(upper=2), pred)["rmse"]


def test_windows_preserve_short_histories_and_motor_boundaries():
    df = history().sample(frac=1, random_state=12)
    df.index = [2] * len(df)
    x = make_windows(df, window=3)
    assert x.shape == (len(df), 3, 15)
    for i, row in enumerate(df.itertuples()):
        cycles = np.maximum(np.arange(row.cycle - 2, row.cycle + 1), 1)
        np.testing.assert_array_equal(x[i, :, 0], cycles)
        np.testing.assert_array_equal(x[i, :, 1], row.unit * 10 + cycles)


def test_features_never_see_later_measurements_or_targets():
    df = add_rul(history())
    early = df["cycle"] <= 3
    changed = df.copy()
    changed.loc[~early, FEATURE_SENSORS] = 10000
    changed["rul"] = -2
    changed["s_6"] = 99
    for transform in [make_windows, make_features]:
        np.testing.assert_allclose(transform(changed)[early], transform(df[early]))


def test_scaler_learns_from_train_cycles_once():
    x = make_windows(history())
    scaler = WindowScaler().fit(x[:7])
    expected = x[:7, -1].mean(axis=0)
    np.testing.assert_allclose(scaler.scaler_.mean_, expected)
    transformed = scaler.transform(x[7:])
    assert transformed.shape == x[7:].shape
    np.testing.assert_allclose(scaler.scaler_.mean_, expected)


def test_scoring_and_refit_use_the_same_winner():
    df = add_rul(history())
    models = {
        "poor": Candidate(make_pipeline(DummyRegressor(strategy="constant", constant=90)), "age"),
        "best": Candidate(make_pipeline(DummyRegressor()), "rolling", 2),
    }
    results, cuts = compare(df, models)
    assert len(cuts) == 5 and cuts["unit"].is_unique
    assert results.loc["best", "engine_rmse"] == score(cuts.rul, cuts.best)["rmse"]
    bundle = fit_winner(df, models, results)
    assert bundle["name"] == "best"
    shuffled = df.sample(frac=1, random_state=9)
    predicted = predict_last(bundle, shuffled)
    assert predicted.index.tolist() == [1, 2, 3, 4, 5]
    assert predicted.cycle.tolist() == [3, 4, 5, 6, 7]
    np.testing.assert_allclose(predicted.prediction, df.rul.clip(upper=2).mean())


@pytest.mark.parametrize(
    "error", ["missing", "empty", "gap", "duplicate", "nan", "negative", "bool", "fraction"]
)
def test_bad_history_is_rejected(error):
    df = history()
    if error == "missing":
        df = df.drop(columns="s_2")
    elif error == "empty":
        df = df.iloc[:0]
    elif error == "gap":
        df = df.drop(index=1)
    elif error == "duplicate":
        df = pd.concat([df, df.iloc[[1]]])
    elif error == "nan":
        df.loc[0, "s_2"] = np.nan
    elif error == "bool":
        df["s_2"] = True
    elif error == "fraction":
        df["unit"] = df["unit"] + 0.5
    else:
        df.loc[0, "unit"] = -1
    with pytest.raises(ValueError):
        check_history(df)


def test_small_lstm_roundtrip(tmp_path):
    import joblib

    pytest.importorskip("tensorflow")
    df = add_rul(history())
    x = model_inputs(df, "sequence")
    model = make_pipeline(WindowScaler(), LSTMRegressor(epochs=1, batch_size=8))
    model.fit(x, df["rul"])
    bundle = {"inputs": "sequence", "pipeline": model}
    path = tmp_path / "test.joblib"
    joblib.dump(bundle, path)
    y = predict_history(joblib.load(path), df).prediction
    assert len(y) == len(df) and (y > 0).all()
    np.testing.assert_allclose(y, model.predict(x), rtol=1e-6)
