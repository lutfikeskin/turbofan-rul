import pandas as pd
import pytest

from src.features import FEATURE_SENSORS, make_features


def test_feature_alignment_and_motor_boundaries():
    df = pd.DataFrame({name: [30, 100, 10, 20] for name in FEATURE_SENSORS})
    df["unit"] = [1, 2, 1, 1]
    df["cycle"] = [3, 1, 1, 2]
    df["rul"] = 42
    df["s_6"] = 21.6
    df.index = [8, 2, 5, 5]
    original = df.copy()

    x = make_features(df)
    pd.testing.assert_frame_equal(df, original)
    assert x.index.equals(df.index)
    assert x.shape == (4, 85)
    assert not {"unit", "rul"} & set(x)
    assert not any(name.startswith("s_6") for name in x)
    assert x["s_2_mean_5"].tolist() == [20, 100, 10, 15]
    assert x["s_2_std_20"].tolist() == pytest.approx([(200 / 3) ** 0.5, 0, 0, 5])
    assert x["s_2_diff"].tolist() == [10, 0, 0, 10]


def test_windows_exclude_old_and_future_cycles():
    df = pd.DataFrame({name: range(1, 23) for name in FEATURE_SENSORS})
    df["unit"] = 1
    df["cycle"] = range(1, 23)
    x = make_features(df)
    assert x.loc[20, "s_2_mean_5"] == 19
    assert x.loc[20, "s_2_mean_20"] == 11.5
    pd.testing.assert_frame_equal(x.iloc[:21], make_features(df.iloc[:21]))
