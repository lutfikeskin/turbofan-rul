# Yol haritası

**Soru:** Bir motorun şu ana kadarki sensör geçmişine bakarak kaç döngü ömrü kaldığını söyleyebilir miyiz?

**Teslim:** Karşılaştırılmış modeller, hata analizi, kayıtlı en iyi model, Streamlit arayüzü ve sunum.

## Nasıl ilerliyoruz?

Sabit rol yok. Her konu bir adım ve her adımda üçümüz de çalışıyoruz:

1. **Böl:** Adımın üç parçasını sabah paylaşın. Her adımda parça numaranızı değiştirin ki hep aynı tür iş size düşmesin.
2. **Yap:** Herkes kendi parçasını yazar.
3. **Birlikte kontrol et:** Akşam herkes kendi kodunu diğer ikisine anlatır, sonuçlar birleştirilir ve o adımın tek sunum slaytı yazılır.
4. **İlerle:** Ekip kontrolü bitmeden sonraki adıma geçilmez.

## Plan: 17–22 Aralık

| Adım | Gün | Parça 1 | Parça 2 | Parça 3 | Akşam ekip kontrolü |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Veri ve ortak ölçüm** | 17 Ara Per | `load_cycles`, `load_test_rul` | `add_rul`, `last_cycles` | `score`, `engine_folds` | Testler geçiyor, ortak kararlar yazıldı |
| **2. EDA** | 18 Ara Cum, öğlene kadar | Motor ömürleri ve bilgi taşımayan sütunlar | Sensörlerin arızaya doğru değişimi | Sensörler arası korelasyon | Kullanılacak sensörler seçildi (öğlen) |
| **3. Özellikler, PCA, baseline** | 18 Ara Cum, öğleden sonra | Rolling özellikler | PCA'lı / PCA'sız karşılaştırma | Sabit tahmin ve Linear Regression | İlk skorlar tabloda |
| **4. Modeller** | 19 Ara Cmt | Random Forest | XGBoost | RUL üst sınırı deneyi | En iyi model seçildi ve joblib ile kaydedildi |
| **5. Hata analizi ve arayüz** | 20 Ara Paz | Tahmin hatalarının analizi | Streamlit: motor seçimi, sensör grafiği | Streamlit: modeli yükleme, tahmin | Proje uçtan uca çalışıyor, LSTM kararı verildi |
| **6. LSTM\*** | 21 Ara Pzt | Pencereleri hazırlama | Küçük LSTM modeli ve eğitimi | Aynı motorlarda klasik modelle karşılaştırma | Test seti bir kez açıldı, kod donduruldu |
| **7. Teslim** | 22 Ara Sal | Problem ve veri anlatımı | Yöntem ve sonuçlar | Demo ve sınırlar | Prova yapıldı, teslim edildi |

\* Arayüz bilerek LSTM'den önce: LSTM yetişmese de elinizde tam bir proje olur. Karar "hayır" ise 21 Aralık'ta parçalar şöyle: XGBoost ayarı, özellik iyileştirme, arayüz ve README düzeltmeleri.

**Parçalar birbirini beklemesin:** 3. adımda PCA ve baseline ham sensörlerle başlar, rolling özellikler akşam eklenir. 6. adımda modeli yazan kişi, pencereler hazır olana kadar aynı boyutta rastgele bir diziyle dener.

**Geride kalırsanız** önce LSTM'i, sonra XGBoost ayarını çıkarın. Ortak ölçümü ve hata analizini çıkarmayın.

## Ortak değerlendirme kararları (17 Aralık)

| Konu | Karar |
| :--- | :--- |
| Bölme | Tüm modeller aynı 5 GroupKFold bölmesini kullanır. Gruplar `unit` ile belirlenir. |
| Model seçimi | Her doğrulama motorundan bir tahmin alıp beş turdaki 100 tahmini birleştirin. En düşük RMSE kazanır. MAE de raporlanır. |
| Kesim noktası | Motorları `unit` sırasıyla işleyin. Her motor için ilk döngüden arızadan bir önceki döngüye kadar eşit olasılıkla tek bir döngü seçin. Kesimleri bir kez üretip tüm deneylerde sabit tutun. |
| Ek kontrol | Tüm doğrulama satırlarının tahminlerini birleştirerek MAE ve RMSE hesaplayın. Burada uzun ömürlü motorların ağırlığı daha fazladır. |
| RUL | Önce sınırsız hedefle eğitin. 4. adımda eğitim hedefini 125 ile sınırlayarak karşılaştırın. Her iki deneyde de gerçek RUL sınırsız kalır. |
| Rastgelelik | Kesimler ve rastgelelik kullanan modeller için tohum 42. Mevcut GroupKFold karıştırma yapmaz. |
| Sensörler | EDA’daki 15 sensörden 14’ünü kullanıyoruz. `s_6` ve tüm türevleri model girdilerinden ve PCA’dan çıkarılacak. |

Gerçek RUL'u tam eğitim geçmişinden hesaplayın. Kesim noktasındaki özellikler yalnızca o ana kadar görülen ölçümleri kullanır. Kesilmiş geçmişin son satırına yeniden RUL hesaplamak hedefi hatalı biçimde sıfırlar.

Bu yöntem testteki motor başına tek tahmin koşulunu taklit eder. NASA'nın kesim dağılımını bildiğimizi varsaymıyoruz. Final test verisi model seçiminin dışında kalır.

## Beş tuzak

1. **Satıra göre bölmek.** Aynı motorun komşu döngüleri neredeyse aynıdır; model motoru ezberler, skor sahte biçimde iyi çıkar.
2. **Bütün veriye `fit` etmek.** Scaler ve PCA validation'ı görmemeli. `Pipeline` bunu sizin yerinize yapar.
3. **Geleceğe bakan özellik.** Rolling hesap motor sınırını aşmamalı ve ileriye bakmamalı.
4. **Test setine tekrar tekrar bakmak.** Final skoru yalnızca 100 motordan, yani 100 tahminden gelir. Ona bakarak seçim yaparsanız artık test olmaz.
5. **Doğrulama ile testi aynı sanmak.** Doğrulamada motorların bütün ömrü var; test motorları arızadan önce bir noktada kesilmiş. İki skor farklı çıkarsa önce buna bakın.

## LSTM kararı (20 Aralık akşamı)

Üçü de "evet" ise başlayın:
- Arayüz kayıtlı bir modelle uçtan uca çalışıyor mu?
- Random Forest, Linear Regression ile aynı fold'larda karşılaştırıldı mı?
- Üçünüz de Sprint 16 RNN dersini izlediniz mi?

Başlamadan cevaplayın: En kısa test motoru kaç döngü? Pencere boyunuz bundan uzunsa o motora ne yapacaksınız?

## Kurs karşılığı

| Aşama | Ders |
| :--- | :--- |
| Ortak fonksiyonlar | Sprint 12: Kodlamanın Temelleri |
| Linear Regression, özellikler, PCA | Sprint 13: ML Temelleri |
| Random Forest, XGBoost, ayar, Pipeline | Sprint 14: Gelişmiş Modeller |
| LSTM | Sprint 16: RNN |
| Zaman sızıntısı | Sprint 17: Zaman Serileri |
| Model kaydı, Streamlit | Sprint 19: MLOps |

## Skor tablosu

Her denemeyi, kötü çıkanları da yazın. Motor başına MAE değerini Not sütununa ekleyin.

| Tarih | Model | Özellikler | RUL sınırı | Tüm satırlar MAE | Tüm satırlar RMSE | Motor başına RMSE (ana) | Not | Yapan |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| 17 Aralık | DummyRegressor (ortalama) | yok | yok | 56,86 | 68,88 | 63,95 | Motor başına MAE 52,78. Kesimler için NumPy default_rng(42) kullanıldı. | Ekip |
| 17 Aralık | Doğrusal regresyon | 14 sensör | yok | 34,22 | 44,81 | 41,44 | Motor başına MAE 31,01 | Ekip |
| 17 Aralık | Doğrusal regresyon | 14 sensör + cycle | yok | 31,06 | 40,58 | 38,75 | Motor başına MAE 29,98 | Ekip |
| 17 Aralık | Doğrusal regresyon | 85 özellik | yok | 30,21 | 39,79 | 37,91 | Motor başına MAE 28,68. 100 kesimde 3 negatif tahmin. | Ekip |
| 17 Aralık | Doğrusal regresyon + PCA | 85 özellik, %95 varyans | yok | 31,50 | 41,25 | 39,57 | Motor başına MAE 29,38 | Ekip |

**Final test skoru (21 Aralık akşamı, bir kez):**

## Çalışma düzeni

- Sabah 10 dakika: parçaları paylaşın. Akşam: ekip kontrolü.
- Herkes kendi parçasını kendi branch'inde yazar; ekip kontrolünde birlikte `main`e alınır.
- Aynı notebook'ta aynı anda çalışmayın, birleştirmesi zordur. Kendi kopyanızı açın (ör. `01_eda_parca2.ipynb`), akşam tek notebook'ta toplayın.
- 45 dakikadan uzun takılırsanız akşamı beklemeden ekibe yazın.
