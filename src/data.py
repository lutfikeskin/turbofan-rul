from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"s_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS


def load_cycles(split: str) -> pd.DataFrame:
    if split not in {"train", "test"}:
        raise ValueError("Veri bölümü train veya test olmalı.")
    path = RAW / f"{split}_FD001.txt"
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df.columns = COLUMNS
    return df


def load_test_rul() -> pd.Series:
    path = RAW / "RUL_FD001.txt"
    labels = pd.read_csv(path, sep=r"\s+", header=None)
    labels.columns = ["rul"]
    rul = labels["rul"]
    rul.index = range(1, len(rul) + 1)
    return rul


def add_rul(df: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = max_cycle - df["cycle"]
    if cap is not None:
        df["rul"] = df["rul"].clip(upper=cap)
    return df


def last_cycles(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["unit", "cycle"])
    return df.groupby("unit").tail(1)
