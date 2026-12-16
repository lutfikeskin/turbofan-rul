# Uçak motorlarında kestirimci bakım

NASA C-MAPSS FD001 verisiyle kalan kullanım ömrü (RUL) tahmini. Üç kişilik Data Science bitirme projesi.

## Kurulum

Python 3.12 kullanın; üçünüzde de aynı sürüm olsun.

```bash
git clone https://github.com/lutfikeskin/turbofan-rul.git
cd turbofan-rul
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/download_data.py
python -m pytest -q
```

İlk çalıştırmada testler `NotImplementedError` ile kalır. Bu beklenen durumdur: `src/data.py` ve `src/evaluate.py` içindeki fonksiyonları siz yazdıkça geçerler.

## Nereden başlanır?

1. [YOL_HARITASI.md](YOL_HARITASI.md): adımlar, takvim ve ortak kararlar
2. [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb): ilk notebook
3. [src/data.py](src/data.py), ardından [src/evaluate.py](src/evaluate.py): ortak fonksiyonlar

## Veri

[NASA Open Data Portal: C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
