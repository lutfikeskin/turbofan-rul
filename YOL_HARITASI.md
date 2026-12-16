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

## 1. adımda birlikte verilecek kararlar

Bunlar kesinleşmeden modele geçmeyin; yoksa skorlarınız birbiriyle karşılaştırılamaz.

| Karar | Öneri | Sizin kararınız |
| :--- | :--- | :--- |
| Bölme | 5 fold, motora göre | |
| Ana metrik | RMSE; yanında MAE | |
| RUL üst sınırı | Önce sınırsız; 4. adımda 125 ile karşılaştırın | |
| Hangi satırlarda skor? | Bütün satırlar + teste benzer skor (aşağıda) | |
| Skorda gerçek değer | Sınırsız RUL; eğitimde sınır kullansanız bile | |
| Rastgelelik | Her yerde `random_state=42` | |

**RUL üst sınırı neden var?** Yeni bir motorda yıpranma sensörlere henüz yansımamış olabilir. O dönemde "300 mü, 250 mi kaldı?" sorusunun cevabı veride olmayabilir. Literatürde bu yüzden RUL çoğunlukla 125–130 civarında kesilir. Bunu kabul etmek yerine kendi verinizde sınayın.

**Teste benzer skor nedir?** Test motorları arızadan önce bir noktada kesilmiş ve her birinden tek tahmin isteniyor. Doğrulamada ise motorun bütün ömrü var. Bunu taklit etmek için her validation motorunu rastgele bir döngüde kesip yalnızca o satırı skorlayın (kesim noktaları sabit kalsın, herkes aynısını kullansın).

Önce tartışın: Arızasına 300 döngü kalmış bir satır, test setinin sorduğu soruya benziyor mu? Sınırlı bir model bu satırlarda nasıl görünür? RUL sınırı deneyini iki skorla da okuyun.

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

Her denemeyi, kötü çıkanları da yazın. Sunumun ana tablosu bu olacak.

| Tarih | Model | Özellikler | RUL sınırı | CV MAE | CV RMSE | Teste benzer RMSE | Not | Yapan |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| | Sabit tahmin (ortalama) | yok | yok | | | | Geçilmesi gereken çizgi | |

**Final test skoru (21 Aralık akşamı, bir kez):**

## Çalışma düzeni

- Sabah 10 dakika: parçaları paylaşın. Akşam: ekip kontrolü.
- Herkes kendi parçasını kendi branch'inde yazar; ekip kontrolünde birlikte `main`e alınır.
- Aynı notebook'ta aynı anda çalışmayın, birleştirmesi zordur. Kendi kopyanızı açın (ör. `01_eda_parca2.ipynb`), akşam tek notebook'ta toplayın.
- 45 dakikadan uzun takılırsanız akşamı beklemeden ekibe yazın.
