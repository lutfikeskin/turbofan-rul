import numpy as np
import pandas as pd

FEATURE_SENSORS = [
    "s_2",
    "s_3",
    "s_4",
    "s_7",
    "s_8",
    "s_9",
    "s_11",
    "s_12",
    "s_13",
    "s_14",
    "s_15",
    "s_17",
    "s_20",
    "s_21",
]
WINDOWS = (5, 20)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    ordered = df.reset_index(drop=True).sort_values(["unit", "cycle"])
    sensors = ordered.groupby("unit", sort=False)[FEATURE_SENSORS]
    parts = [ordered[["cycle", *FEATURE_SENSORS]]]

    for window in WINDOWS:
        rolling = sensors.rolling(window, min_periods=1)
        mean = rolling.mean().droplevel(0)
        std = rolling.std(ddof=0).droplevel(0)
        parts.append(mean.add_suffix(f"_mean_{window}"))
        parts.append(std.add_suffix(f"_std_{window}"))

    diff = sensors.diff()
    diff.loc[~ordered["unit"].duplicated()] = 0
    parts.append(diff.add_suffix("_diff"))

    features = pd.concat(parts, axis=1).sort_index()
    features.index = df.index
    return features


def make_windows(df: pd.DataFrame, window: int = 20) -> np.ndarray:
    """Her satır için o motorun güncel ölçümüyle biten sabit uzunlukta geçmiş."""
    if window < 1:
        raise ValueError("Pencere boyu en az 1 olmalı.")
    ordered = df.reset_index(drop=True).sort_values(["unit", "cycle"])
    columns = ["cycle", *FEATURE_SENSORS]
    windows = np.empty((len(df), window, len(columns)), dtype=np.float32)
    for _, engine in ordered.groupby("unit", sort=False):
        values = engine[columns].to_numpy(dtype=np.float32)
        # Kısa geçmişi soldan ilk ölçümle tamamla. Başka bir motordan veri alma.
        padded = np.pad(values, ((window - 1, 0), (0, 0)), mode="edge")
        view = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
        windows[engine.index] = view.swapaxes(1, 2)
    return windows


def model_inputs(df: pd.DataFrame, kind: str) -> pd.DataFrame | np.ndarray:
    """Eğitim, demo ve finalde aynı sütunlar ve sıra kullanılır."""
    if kind == "sensors":
        return df[FEATURE_SENSORS]
    if kind == "age":
        return df[["cycle", *FEATURE_SENSORS]]
    if kind == "rolling":
        return make_features(df)
    if kind == "sequence":
        return make_windows(df)
    raise ValueError(f"Bilinmeyen özellik grubu: {kind}")
