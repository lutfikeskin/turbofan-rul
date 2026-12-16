"""FD001 dosyalarını NASA'dan indirir ve data/raw altına koyar."""
import hashlib
import io
import zipfile
from pathlib import Path

import requests

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
FILES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt", "readme.txt"]
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    if all((RAW / name).exists() for name in FILES):
        print("Veri zaten var:", RAW)
        return
    print("İndiriliyor (yaklaşık 12 MB)...")
    response = requests.get(URL, timeout=120)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != SHA256:
        raise SystemExit("Dosya beklenenden farklı; kaynak değişmiş veya indirme bozulmuş olabilir.")
    RAW.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for name in FILES:
            (RAW / name).write_bytes(archive.read(name))
    print("Tamam:", RAW)


if __name__ == "__main__":
    main()
