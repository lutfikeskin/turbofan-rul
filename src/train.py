"""FD001 motor gruplarında modelleri karşılaştır ve kazananı yeniden eğit."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import add_rul, load_cycles
from src.evaluate import engine_folds, fixed_cuts, out_of_fold, score
from src.features import model_inputs
from src.predict import check_history

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


@dataclass(frozen=True)
class Candidate:
    model: Pipeline
    inputs: str
    cap: int | None = None


def candidates(include_lstm: bool = True) -> dict[str, Candidate]:
    from xgboost import XGBRegressor

    linear = make_pipeline(StandardScaler(), LinearRegression())
    pca = make_pipeline(
        StandardScaler(), PCA(n_components=0.95, svd_solver="full"), LinearRegression()
    )
    forest = make_pipeline(
        RandomForestRegressor(
            n_estimators=160,
            max_features=0.5,
            min_samples_leaf=5,
            max_depth=16,
            n_jobs=4,
            random_state=SEED,
        )
    )
    boost = make_pipeline(
        XGBRegressor(
            n_estimators=240,
            learning_rate=0.045,
            max_depth=4,
            min_child_weight=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=4,
            tree_method="hist",
            objective="reg:squarederror",
            n_jobs=4,
            random_state=SEED,
        )
    )
    models = {
        "mean": Candidate(make_pipeline(DummyRegressor()), "sensors"),
        "linear14": Candidate(linear, "sensors"),
        "linear15": Candidate(linear, "age"),
        "linear85": Candidate(linear, "rolling"),
        "pca95": Candidate(pca, "rolling"),
        "linear85_125": Candidate(linear, "rolling", 125),
        "rf": Candidate(forest, "rolling"),
        "rf_125": Candidate(forest, "rolling", 125),
        "xgb": Candidate(boost, "rolling"),
        "xgb_125": Candidate(boost, "rolling", 125),
    }
    if include_lstm:
        from src.lstm import LSTMRegressor, WindowScaler

        sequence = make_pipeline(WindowScaler(), LSTMRegressor(seed=SEED))
        models["lstm"] = Candidate(sequence, "sequence")
        models["lstm_125"] = Candidate(sequence, "sequence", 125)
    return models


def compare(df: pd.DataFrame, models: dict[str, Candidate]):
    """Tek bölme planı ve tek kesim kümesiyle tüm adayları ölç."""
    y = df["rul"]
    folds = engine_folds(df)
    cuts = fixed_cuts(df, SEED)
    examples = df.iloc[cuts][["unit", "cycle", "rul"]].copy()
    fold_id = np.zeros(len(df), dtype=int)
    for number, (_, valid) in enumerate(folds, start=1):
        fold_id[valid] = number
    examples["fold"] = fold_id[cuts]

    matrices = {}
    scores = []
    for name, candidate in models.items():
        kind = candidate.inputs
        if kind not in matrices:
            matrices[kind] = model_inputs(df, kind)
        print(f"{name} eğitiliyor", flush=True)
        pred = out_of_fold(candidate.model, matrices[kind], y, folds, candidate.cap)
        examples[name] = pred[cuts]
        # Hedef sınırı yalnızca fit aşamasında geçerli. Skorlar ham tahminlerledir.
        all_rows = score(y, pred)
        engines = score(y.iloc[cuts], pred[cuts])
        scores.append(
            {
                "model": name,
                "inputs": kind,
                "cap": candidate.cap,
                "row_mae": all_rows["mae"],
                "row_rmse": all_rows["rmse"],
                "engine_mae": engines["mae"],
                "engine_rmse": engines["rmse"],
                "negative": int((pred[cuts] < 0).sum()),
            }
        )
        print(f"  Motor RMSE {engines['rmse']:.4f}   MAE {engines['mae']:.4f}", flush=True)

    results = pd.DataFrame(scores).set_index("model")
    results["cap"] = results["cap"].astype("Int64")
    return results, examples.reset_index(drop=True)


def fit_winner(df, models, results):
    name = results["engine_rmse"].idxmin()
    winner = models[name]
    x = model_inputs(df, winner.inputs)
    y = df["rul"]
    if winner.cap is not None:
        y = y.clip(upper=winner.cap)
    fitted = clone(winner.model).fit(x, y)
    return {
        "name": name,
        "inputs": winner.inputs,
        "cap": winner.cap,
        "pipeline": fitted,
        "engine_rmse": float(results.loc[name, "engine_rmse"]),
    }


def train(output: Path, include_lstm: bool = True):
    reports = output / "reports"
    if (reports / "final.json").exists() or (reports / ".final.pending").exists():
        raise FileExistsError(
            "Final sonucu kayıtlı. Yeni deney için --output runs/deneme kullanın."
        )
    df = add_rul(load_cycles("train"))
    if df["unit"].nunique() != 100 or len(df) != 20631:
        raise ValueError("FD001 eğitim verisi eksik.")
    check_history(df)

    models = candidates(include_lstm)
    results, examples = compare(df, models)
    print("Yeniden eğitim:", results["engine_rmse"].idxmin(), flush=True)
    bundle = fit_winner(df, models, results)
    reports.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    results.to_csv(reports / "validation.csv")
    examples.to_csv(reports / "cuts.csv", index=False)
    joblib.dump(bundle, output / "models" / "fd001.joblib", compress=3)
    print("Kaydedildi:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--classical-only", action="store_true", help="LSTM öncesi karşılaştırma")
    args = parser.parse_args()
    train(args.output, include_lstm=not args.classical_only)
