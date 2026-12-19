"""Kayıtlı modelle tahmin. Bu modül gerçek RUL değerlerini okumaz."""

import numpy as np
import pandas as pd

from src.data import last_cycles
from src.features import FEATURE_SENSORS, model_inputs


def check_history(df: pd.DataFrame):
    columns = ["unit", "cycle", *FEATURE_SENSORS]
    missing = sorted(set(columns) - set(df))
    if missing:
        raise ValueError("Eksik sütunlar: " + ", ".join(missing))
    if df.empty or not df.columns.is_unique or not all(df[c].dtype.kind in "iuf" for c in columns):
        raise ValueError("Motor, döngü ve sensörler için sayısal ölçümler gerekli.")
    if not np.isfinite(df[columns].to_numpy(dtype=float)).all():
        raise ValueError("Ölçümler boş veya sonsuz değer içeremez.")
    ids = df[["unit", "cycle"]]
    if (ids < 1).any().any() or (ids % 1 != 0).any().any():
        raise ValueError("Motor ve döngü numaraları pozitif tam sayı olmalı.")
    ordered = ids.sort_values(["unit", "cycle"])
    expected = ordered.groupby("unit").cumcount() + 1
    if not ordered["cycle"].eq(expected).all():
        raise ValueError("Her motorun döngüleri 1’den başlamalı, eksiksiz ve tekrarsız olmalı.")


def predict_history(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    check_history(df)
    x = model_inputs(df, bundle["inputs"])
    result = df[["unit", "cycle"]].copy()
    result["prediction"] = bundle["pipeline"].predict(x)
    if not np.isfinite(result["prediction"]).all():
        raise ValueError("Model geçerli tahmin üretemedi.")
    return result


def predict_last(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    return last_cycles(predict_history(bundle, df)).set_index("unit")
