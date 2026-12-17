import pandas as pd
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
