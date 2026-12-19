import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold


def score(y_true, y_pred) -> dict:
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
    }


def engine_folds(df: pd.DataFrame, n_splits: int = 5) -> list:
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(df, groups=df["unit"]))


def fixed_cuts(df: pd.DataFrame, seed: int = 42) -> np.ndarray:
    """02_baseline ile aynı sırada, motor başına arızadan önce bir satır konumu."""
    rng = np.random.default_rng(seed)
    cuts = []
    for unit, engine in df.reset_index(drop=True).groupby("unit", sort=True):
        choices = engine.loc[engine["rul"] > 0].sort_values("cycle")
        if choices.empty:
            raise ValueError(f"Motor {unit} için arızadan önce kayıt yok.")
        cuts.append(rng.choice(choices.index))
    return np.asarray(cuts, dtype=int)


def out_of_fold(model, x, y: pd.Series, folds: list, cap: int | None = None) -> np.ndarray:
    """Her satırın tahmini, o motoru eğitimde görmeyen modelden gelir."""
    predictions = np.full(len(y), np.nan)
    for train, valid in folds:
        if np.isfinite(predictions[valid]).any():
            raise ValueError("Bir satır birden fazla doğrulama grubunda.")
        target = y.iloc[train]
        if cap is not None:
            target = target.clip(upper=cap)
        fitted = clone(model).fit(x.take(train, axis=0), target)
        predictions[valid] = fitted.predict(x.take(valid, axis=0))
    if not np.isfinite(predictions).all():
        raise ValueError("Bazı döngüler için geçerli bir doğrulama tahmini yok.")
    return predictions
