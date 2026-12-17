import pandas as pd

FEATURE_SENSORS = [
    "s_2", "s_3", "s_4", "s_7", "s_8", "s_9", "s_11",
    "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21",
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
