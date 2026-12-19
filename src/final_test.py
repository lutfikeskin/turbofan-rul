"""Seçimi tamamlanmış FD001 modelinin tek seferlik final değerlendirmesi."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import load_cycles, load_test_rul
from src.evaluate import score
from src.predict import predict_last

ROOT = Path(__file__).resolve().parents[1]


def score_last(predictions: pd.DataFrame, labels: pd.Series) -> dict:
    """Etiket satırı i, i numaralı motora aittir. Satır sırasına güvenme."""
    if (
        not predictions.index.is_unique
        or not labels.index.is_unique
        or set(labels.index) != set(predictions.index)
    ):
        raise ValueError("Motorlar ile final etiketleri bire bir eşleşmiyor.")
    true = labels.reindex(predictions.index)
    if (true < 0).any() or not np.isfinite(true).all():
        raise ValueError("Geçersiz final etiketi.")
    return score(true, predictions["prediction"])


def _read_saved(destination: Path, digest: str) -> dict:
    saved = json.loads(destination.read_text())
    if saved["model_sha256"] != digest:
        raise ValueError("Kayıtlı final sonucu başka bir modele ait. Test tekrarlanmadı.")
    return saved


def evaluate_once(root: Path = ROOT) -> dict:
    reports = root / "reports"
    destination = reports / "final.json"
    model_path = root / "models" / "fd001.joblib"
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if destination.exists():
        return _read_saved(destination, digest)

    bundle = joblib.load(model_path)
    validation = pd.read_csv(reports / "validation.csv", index_col="model")
    best = validation["engine_rmse"].idxmin()
    if best != bundle["name"] or not np.isclose(
        bundle["engine_rmse"], validation.loc[best, "engine_rmse"]
    ):
        raise ValueError("Kayıtlı model ile doğrulama sonucu uyuşmuyor.")

    # Aynı anda başlatılan ikinci bir işlem de test dosyalarına erişemez.
    pending = reports / ".final.pending"
    with pending.open("x") as output:
        # Başka bir süreç, biz modeli yüklerken sonucunu yayımlamış olabilir.
        if destination.exists():
            output.close()
            pending.unlink()
            return _read_saved(destination, digest)
        test = load_cycles("test")
        if len(test) != 13096 or set(test["unit"]) != set(range(1, 101)):
            raise ValueError("FD001 testi için 100 motor ve 13.096 satır bekleniyor.")
        last = predict_last(bundle, test)
        metrics = score_last(last, load_test_rul())
        result = {
            "model": best,
            "model_sha256": digest,
            "engines": len(last),
            "rows": len(test),
            "min_cycles": int(last.cycle.min()),
            "max_cycles": int(last.cycle.max()),
            **metrics,
        }
        # Yalnızca tahminler kaydedilir. Gerçek test etiketleri raporlara taşınmaz.
        last.to_csv(reports / "test_predictions.csv")
        json.dump(result, output, indent=2)
        output.write("\n")
    pending.replace(destination)
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate_once(), indent=2))
