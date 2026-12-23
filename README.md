# Turbofan motorlarında kalan ömür tahmini

Bir motorun sensör geçmişine bakarak arızaya kaç çalışma döngüsü kaldığını tahmin ettik. [NASA C-MAPSS FD001](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) eğitim kümesindeki 100 motorda 12 deneyi karşılaştırdık. **Random Forest**, bağımsız 100 test motorunda **18,45 döngü ortalama mutlak hata** ve **25,59 döngü RMSE** verdi.

[Sunum](sunum/Turbofan_RUL.pptx) · [Demo ve prova akışı](sunum/README.md) · [12 deneyin sonuçları](reports/validation.csv) · [Hata analizi](notebooks/04_hata_analizi.ipynb) · [Yol haritası](YOL_HARITASI.md)

## Demoyu çalıştırma

Proje klasöründe Python 3.12 ile çalışın. Sanal ortam zaten kuruluysa yalnızca etkinleştirme ve başlatma komutları yeterli.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Windows PowerShell’de etkinleştirme komutu `.\.venv\Scripts\Activate.ps1`. Uygulama [kayıtlı modeli](models/fd001.joblib) ve depoya eklenen [üç eğitim motorunu](data/ornek_motorlar.csv) kullanarak internet bağlantısı olmadan da açılır. Modeli yeniden eğitmek veya TensorFlow kurmak gerekmez.

![Motor 001’in 134. döngüdeki tahmini ve yüksek basınç kompresörünün çıkış statik basıncı](demo/preview.png)

1. **Motor inceleme** sekmesinde Motor 001’i ve 134. döngüyü seçin. Tahmin 65,5 döngüdür. Bu motor 192. döngüde arızalandı, dolayısıyla o noktada 58 döngüsü kalmıştı. Bu örneği eğitim verisinden aldık.
2. Son gözlemi 170’e taşıyın. Tahmin 29,0 döngüye iner. **Sunum → Baştan oynat** ile 170. döngüye kadar tahminin nasıl değiştiğini izleyin. Oynatmayı duraklatıp sürgüyü 134. döngüye geri çekebilirsiniz.
3. **Model sonuçları** sekmesinde **Aynı motorda iki model** bölümüne geçin. Motor 069’da henüz 28 ölçüm varken gerçek kalan ömür 334 döngüydü. Random Forest 155,85 ve LSTM 233,32 döngü tahmin etti. Burada iki model de doğrulanan motoru eğitimde görmedi.

**Ayrıştır** motorun beş bölümünü ayırır. Bir parçaya tıklayın veya çizime odaklanıp 1–5 tuşlarını kullanın. Aynı parçayı yeniden seçerek o bölümdeki sensörler arasında geçiş yapın. Örneğin 03 yüksek basınç kompresörünü, 05 türbini gösterir. Seçim yalnızca incelenen ölçümü değiştirir. Model 14 sensörü birlikte kullanır.

Çizim [iso-figure](https://github.com/MrBongoC/ai-iso-skill) ile hazırlanan temsili bir kesittir. Fan hareketi ve **Akış** çizgileri ölçüm göstermez. [C-MAPSS sensörleri](https://ntrs.nasa.gov/api/citations/20090029214/downloads/20090029214.pdf) gezinmeyi kolaylaştırmak için bölümlere ayrıldı. Vurgulanan parça arıza teşhisi anlamına gelmez.

### Kendi CSV dosyanızı kullanma

**CSV yükle** menüsünden örneği indirebilir veya en fazla 10 MB büyüklüğünde, virgülle ayrılmış bir dosya yükleyebilirsiniz. Ölçüm birimleri ve sensör sırası için [örnek dosyaya](data/ornek_motorlar.csv) bakın.

```text
unit,cycle,s_2,s_3,s_4,s_7,s_8,s_9,s_11,s_12,s_13,s_14,s_15,s_17,s_20,s_21
```

Her motor için `cycle` 1’den başlayıp gözlem anına kadar boşluksuz ve tekrarsız ilerlemeli. Bir dosyada birden çok motor bulunabilir. Satırlar karışık sırada olabilir. Tüm gerekli alanlar sonlu sayılar olmalı. **Tahminleri indir** seçili motorun gösterilen döngüye kadar olan sonuçlarını `unit,cycle,prediction` sütunlarıyla verir.

## Deney ve sonuçlar

Bir döngü için gerçek kalan kullanım ömrü (RUL), motorun arızalandığı döngü ile gözlem döngüsü arasındaki farktır. Doğrulamada her motor için arızadan önceki tek bir döngüyü sabit tuttuk. Aşağıdaki hataların birimi döngüdür. Küçük değer daha iyi sonuçtur.

| Model | Eğitim hedefi | Doğrulama RMSE | Doğrulama MAE |
| --- | --- | ---: | ---: |
| Eğitim ortalaması | Sınırsız | 63,95 | 52,78 |
| Doğrusal regresyon, 85 özellik | Sınırsız | 37,91 | 28,68 |
| XGBoost | Sınırsız | 37,66 | 25,62 |
| **Random Forest** | **Sınırsız** | **36,69** | **24,65** |
| LSTM, 20 döngü | Sınırsız | 40,68 | 28,01 |
| LSTM, 20 döngü | En çok 125 | 41,52 | 25,63 |

Önceden seçtiğimiz ölçüt motor başına hata karelerinin ortalamasının kareköküydü (RMSE). Bu ölçüt büyük hatalara daha fazla ağırlık verir. Ortalama mutlak hatayı da (MAE) raporladık. [Aynı 100 kesimde](reports/cuts.csv) Random Forest 52 motorda, sınırsız LSTM 48 motorda gerçeğe daha yakındı. LSTM’de 125 döngü sınırı MAE’yi düşürdü, RMSE’yi artırdı. Diğer üç sınır deneyinde de RMSE arttı.

**En önemli sınırlama** uzun kalan ömürlerde görüldü. Gerçek ömrü 125 döngüyü aşan 31 motorda Random Forest’ın MAE değeri 34,84 döngüydü. Son 30 döngüsündeki 16 motorda MAE 9,26’ya indi. Bu gruptaki 11 motorda model kalan süreyi fazla tahmin etti.

**Bağımsız test** için modeli `ba0f59b` sürümünde sabitledik. 100 eğitim motorunun 20.631 döngüsüyle yeniden eğitilmiş bu modeli 100 yeni motorun son gözleminde bir kez ölçtük. [Sonuç](reports/final.json) kayıtlı modelin SHA-256 değerini içerir. [Tahmin dosyası](reports/test_predictions.csv) gerçek test etiketlerini içermez. Doğrulama kesimlerini biz seçtik, testteki son gözlemleri NASA belirledi. İki skorun farkını tek başına model iyileşmesi olarak yorumlayamayız.

FD001 tek çalışma koşulunu ve tek arıza türünü simüle eder. Bu eğitim projesi gerçek uçuş veya bakım kararları için kullanılamaz.

## Tam veri ve notebook’lar

```bash
python src/download_data.py
python -m pytest -q
python -m jupyter lab
```

İndirme betiği [NASA arşivinin](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) SHA-256 değerini kontrol eder ve FD001 dosyalarını `data/raw/` dizinine açar. Tam veri indirildiğinde uygulamayı yenileyerek 100 eğitim motorunu görebilirsiniz. Temel kurulumda Keras testi, eğitim dosyası yoksa tam veri kontrolü atlanır. Test dosyalarına ihtiyaç duyan birim testleri sentetik kayıtlarla çalışır.

| Notebook | İçerik |
| --- | --- |
| [01 · Veri analizi](notebooks/01_eda.ipynb) | Motor ömürleri, sensör seçimi, korelasyon |
| [02 · Referans modeller](notebooks/02_baseline.ipynb) | Motor grupları, sabit tahmin, doğrusal regresyon ve PCA |
| [03 · Modeller](notebooks/03_modeller.ipynb) | Ortak kesimler, LSTM pencereleri, 12 deneyin kayıtlı tahminlerinden yeniden hesaplanan hatalar |
| [04 · Hata analizi](notebooks/04_hata_analizi.ipynb) | Ömür aralıkları, en büyük sapmalar, negatif sonuçlar ve kayıtlı test ölçümü |

## Karşılaştırmayı yeniden üretme

İlk olarak tam eğitim verisini indirin. LSTM dahil tüm modelleri eğitmek için aynı sanal ortamda aşağıdaki komutları çalıştırın.

```bash
python -m pip install -r requirements-lstm.txt
python -m pytest -q
python -m src.train --output runs/tekrar
```

Yalnızca klasik modeller için temel kurulum ve `python -m src.train --classical-only --output runs/klasik` yeterlidir. macOS’ta XGBoost `libomp.dylib` bulamazsa eğitimden önce `brew install libomp` kullanabilirsiniz. Bu projede scikit-learn paketiyle gelen kütüphaneyi aynı terminal oturumunda şu şekilde kullandık.

```bash
export DYLD_FALLBACK_LIBRARY_PATH="$(python -c 'from pathlib import Path; import sklearn; print(Path(sklearn.__file__).parent / ".dylibs")')${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
```

- [Veri ve özellikler](src/features.py) motor içindeki güncel 14 sensörü, döngüyü, son 5 ve 20 döngünün ortalama ve standart sapmalarını, bir önceki döngüden farkları birleştirir. 85 girdinin hiçbirinde motor kimliği, gelecek ölçüm veya gerçek RUL yoktur.
- [Doğrulama](src/evaluate.py) beş turda 80 motoru eğitime, 20 motoru doğrulamaya ayırır. Tohum 42’dir. Dönüşümler her turdaki eğitim motorlarına uydurulur. 125 sınırı yalnızca o turun eğitim etiketlerine uygulanır.
- [LSTM](src/lstm.py) her örnekte 20 ardışık döngünün 15 değerini kullanır. Kısa geçmişi soldan ilk ölçümle tamamlarız. Ölçeklemeye her gerçek eğitim döngüsü bir kez katılır.
- [Eğitim](src/train.py) en düşük motor RMSE değerini seçer. Yeni çalıştırmanın raporları ve modeli `--output` dizinine yazılır. Varsayılan dizinde final sonucu kayıtlıysa eğitim durur.
- [Final değerlendirmesi](src/final_test.py) için `python -m src.final_test` bu sürümde modelin dosya özetini kontrol eder ve kayıtlı sonucu gösterir. Uygulama, notebook’lar ve karşılaştırma komutları gerçek test etiketlerini yeniden açmaz.
