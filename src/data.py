"""Ortak veri fonksiyonları. Üçünüz de yalnızca bunları kullanın.

Kontrol: python -m pytest -q tests/test_data.py
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"s_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS


def load_cycles(split: str) -> pd.DataFrame:
    """split: "train" veya "test". 26 sütunlu, COLUMNS adlarını taşıyan tabloyu döndürür.

    İpucu: Dosyayı önce bir metin editöründe açın. Başlık satırı var mı?
    Sütunları ne ayırıyor? pd.read_csv'nin sep, header ve names parametrelerine bakın.
    """
    raise NotImplementedError("TODO")


def load_test_rul() -> pd.Series:
    """Test motorlarının gerçek RUL değerleri. index: unit (1..100), ad: "rul".

    İpucu: Dosyada motor numarası yok, yalnızca sıra var.
    """
    raise NotImplementedError("TODO")


def add_rul(df: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """Eğitim tablosunun kopyasına "rul" sütunu ekler. Girdiyi değiştirmez.

    Her motor son döngüsünde arızalanır; o satırda rul = 0 olmalı.
    cap verilirse rul en fazla cap olabilir.

    İpucu: Her satıra kendi motorunun son döngüsünü yazmak gerekiyor.
    groupby(...).max() ile groupby(...).transform("max") arasındaki fark nedir?
    """
    raise NotImplementedError("TODO")


def last_cycles(df: pd.DataFrame) -> pd.DataFrame:
    """Her motorun yalnızca son döngüsünü döndürür (motor başına 1 satır, unit'e göre sıralı).

    Nerede lazım: Test setinde gerçek RUL yalnızca son döngü için biliniyor.
    """
    raise NotImplementedError("TODO")
