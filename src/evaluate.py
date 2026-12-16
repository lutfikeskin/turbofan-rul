"""Ortak değerlendirme. Her model buradaki iki fonksiyonla ölçülür.

Kontrol: python -m pytest -q tests/test_evaluate.py
"""
import pandas as pd


def score(y_true, y_pred) -> dict:
    """{"mae": ..., "rmse": ...} döndürür (float).

    Düşünün: Bir motorda 40 döngü yanılmak, dört motorda 10'ar döngü
    yanılmaktan daha mı kötü? MAE ve RMSE bu soruya farklı cevap verir.
    """
    raise NotImplementedError("TODO")


def engine_folds(df: pd.DataFrame, n_splits: int = 5) -> list:
    """Satır konumlarından oluşan (train_idx, val_idx) çiftlerinin listesi.

    Kural: Bir motorun bütün satırları aynı tarafta kalır.

    İpucu: sklearn.model_selection içinde "Group" ile başlayan sınıflara bakın.
    Düşünün: Rastgele satır bölseydik skor neden gerçekte olduğundan iyi çıkardı?
    """
    raise NotImplementedError("TODO")
