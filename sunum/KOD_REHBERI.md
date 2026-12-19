# Kodda bir tahminin izini sürmek

Uygulamada **Model sonuçları → Aynı motorda iki model** bölümünde LSTM ve Motor 069’u seçin. Aşağıdaki adımlar bu motorun [doğrulama kaydını](../reports/cuts.csv) izliyor. Motor 69’un 28. döngüsünde Random Forest **155,85**, LSTM **233,32** döngü ömür tahmin etti. Gerçekte **334** döngü kalmıştı.

## 1. Tahmin anında hangi bilgiler var?

| Kod | Satırların yaptığı işlem | Motor 69’da karşılığı |
| --- | --- | --- |
| [data.py 29–35](../src/data.py#L29-L35) | `groupby` motorları ayırır. `transform("max")` her satıra o motorun arıza döngüsünü taşır. Çıkarma işlemi hedefi üretir. | Motor 362. döngüde arızalandı. 362 − 28 = 334. Bu bilgiyi yalnızca eğitim hedefi ve hata hesabı için kullanıyoruz. |
| [evaluate.py 15–17](../src/evaluate.py#L15-L17) | `GroupKFold` bir motora ait tüm satırları aynı grupta tutar. | Motor 69 ilk turda doğrulama grubunda. O turdaki modellerin eğitiminde bu motordan tek bir döngü bile yok. |
| [evaluate.py 20–29](../src/evaluate.py#L20-L29) | `default_rng(42)` aynı seçimi tekrarlamayı sağlar. `rul > 0` arıza anını dışarıda tutar. `choice` motor başına tek satır seçer. | Bu motor için olası döngüler 1–361. Ortak kesim 28. döngü. |
| [features.py 23–26](../src/features.py#L23-L26) | Önce motor ve döngüye göre sıralar, sonra 14 sensörü motor içinde gruplar. | `unit` grubu belirler. Girdilerde yalnızca sensörler, onlardan türetilen sütunlar ve `cycle` bulunur. |

**Kesimden sonra hedefi yeniden hesaplamak neden hata olur?** İlk 28 kaydı alıp `add_rul` çalıştırsaydık, fonksiyon 28’i arıza döngüsü sanırdı. Son satırın hedefi yanlışlıkla 28 − 28 = 0 olurdu. Bu yüzden gerçek hedefi tam eğitim geçmişinden, model girdilerini yalnızca o ana kadarki ölçümlerden elde ediyoruz.

## 2. Aynı geçmişi iki model nasıl kullanıyor?

Motor 69’un 11. sensöründe 24–28. döngülerde sırasıyla 47,25, 47,30, 47,40, 47,24 ve 47,39 ölçüldü.

| Kod | Hesap | Sonuç |
| --- | --- | --- |
| [features.py 28–33](../src/features.py#L28-L33) | `rolling(5)` güncel döngüyle önceki dört döngüyü alır. `ddof=0` standart sapmayı pencere uzunluğuna göre hesaplar. | Beşli ortalama 47,316 ve standart sapma 0,0677. Yirmili ortalama 47,3385. |
| [features.py 35–41](../src/features.py#L35-L41) | `diff` önceki döngünün ölçümünü çıkarır. İlk döngünün farkı sıfırdır. Sütunlar birleştirilir ve özgün satır sırasına döner. | 47,39 − 47,24 = 0,15. Her sensör için altı değer ve bir döngü sayısı, toplam 14 × 6 + 1 = 85 girdi. |
| [features.py 44–57](../src/features.py#L44-L57) | LSTM için motor içinde sabit uzunlukta diziler oluşturur. Kısa geçmişte eksik ilk adımları en eski ölçümle tamamlar. | 28. döngüde 9–28 arası 20 gerçek kayıt var. Her adımda 14 sensör ve bir döngü numarası bulunuyor. |
| [lstm.py 8–16](../src/lstm.py#L8-L16) | `fit` ölçekleme için her eğitim penceresinin son adımını kullanır. `transform` aynı dönüşümü tüm adımlara uygular. | Komşu pencerelerde tekrarlanan ölçümler ortalamayı hesaplarken fazladan ağırlık almaz. Motor 69 ölçeklemeyi etkilemez. |
| [lstm.py 22–37](../src/lstm.py#L22-L37) | 32 LSTM birimini 16 nöronlu katmana bağlar. Son katmandaki `softplus` pozitif bir değer üretir. | Model 20 × 15 girdiden bir kalan ömür tahmini üretir. |
| [lstm.py 39–60](../src/lstm.py#L39-L60) | Tohumu ayarlar, hedefi 100’e böler, 20 epoch eğitir ve ağırlıkları saklar. Tahminde tekrar 100 ile çarpar. | LSTM sonucunu diğer modellerle aynı birimde, döngü olarak okuruz. |

## 3. Tek örnekten model kararına

1. [train.py 34–84](../src/train.py#L34-L84) her aday için modeli, girdi grubunu ve varsa hedef sınırını bir arada tutar. Random Forest 160 ağaçtan oluşur. Ağaç derinliği en fazla 16, yaprak başına örnek sayısı en az 5’tir.
2. [train.py 87–105](../src/train.py#L87-L105) motor gruplarını ve kesimleri aday döngüsünden önce bir kez oluşturur. [evaluate.py 32–45](../src/evaluate.py#L32-L45) her turda yeni bir model kopyası eğitir. 125 sınırı yalnızca eğitim hedeflerine uygulanır. Motor 69’un gerçek ömrü her deneyde 334 kalır.
3. [train.py 106–126](../src/train.py#L106-L126) tüm satırların hatasını ve motor başına tek tahminin hatasını ayrı hesaplar. Motor 69’da mutlak hata Random Forest için **178,15**, LSTM için **100,68** döngü. Bu tek motor, Random Forest’ın 100 doğrulama tahminindeki toplam kare hatasının **%23,6**’sını oluşturuyor.
4. [train.py 129–144](../src/train.py#L129-L144) en düşük motor RMSE değerini bulur. Random Forest 36,69 ile LSTM’nin 40,68 döngülük sonucundan daha düşük hata verdi. Kazananı 100 motorun tüm ölçümleriyle yeniden eğitir. [train.py 146–166](../src/train.py#L146-L166) modeli ve raporları kaydeder.
5. [final_test.py 39–82](../src/final_test.py#L39-L82) dosya özetini denetler ve kayıtlı sonuç varsa onu döndürür. İlk değerlendirmede [predict.py 28–39](../src/predict.py#L28-L39) her motorun son tahminini seçer. [final_test.py 18–29](../src/final_test.py#L18-L29) gerçek etiketleri motor numarasına göre hizalayıp hatayı hesaplar.

## 4. İki sekmede aynı motor neden farklı sonuç verebilir?

[Motor inceleme](../app.py#L111-L150) seçilen döngüden sonrasını gizler. Tahmini, 100 motorun tamamıyla eğittiğimiz kayıtlı model üretir. [Model sonuçları](../app.py#L153-L198) ise o motor eğitim dışında tutulduğunda üretilmiş tahminleri dosyadan okur. Modelleri karşılaştırırken ikinci sekmeyi kullanıyoruz.

[Prova akışına dön](README.md) · [Hata analizini aç](../notebooks/04_hata_analizi.ipynb)
