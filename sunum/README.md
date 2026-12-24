# Turbofan RUL sunum provası (3 kişi · 10 dakika · Streamlit)

[Uygulamayı aç (`app.py`)](../app.py) · [Yedek PowerPoint sunumu](Turbofan_RUL.pptx) · [Motor 69’u kodda izle](KOD_REHBERI.md) · [Kurulum](../README.md)

Tüm sunum tek bir tarayıcı sekmesinden, üç sekmeli Streamlit uygulaması üzerinden yürütülür. Sağ üstteki **Görünüm** menüsünden salon ışığına göre renk paleti ve sayfa arka planı canlı değiştirilebilir. [PowerPoint sunumu](Turbofan_RUL.pptx) yedek olarak klasörde tutulur.

## Üç kişilik 10 dakikalık akış ve dağılım

| Kişi | Süre | Streamlit Sekmesi | Anlatılacak konular |
| :--- | :--- | :--- | :--- |
| **1. Konuşmacı** | **0:00 – 3:00** *(3 dk)* | **1 · Problem ve veri** | Önleyici bakım (predictive maintenance) sorusu ve NASA FD001 verisi (100 eğitim motoru, 20.631 satır). Motor 1 örneğiyle hedef hesabı (`192 − 134 = 58`) ve 100 motorun ömür dağılımı. 14 sensör seçimi (`s_6` neden çıktı), 85 `rolling/diff` özelliği vs LSTM `20 × 15` penceresi ve veri sızıntısını önleyen 3 kural (`GroupKFold`, `Pipeline`, kilitli test seti). |
| **2. Konuşmacı** | **3:00 – 6:30** *(3,5 dk)* | **2 · Model sonuçları** | 12 modelin aynı 5 motor bölmesinde ve 100 sabit kesimde yarışı. Dummy (63,95) → Linear (37,91) → XGBoost (37,66) → **Random Forest (36,69 RMSE)**. LSTM’i (40,68) neden denediğimiz, neden özet özellikli Random Forest’ın kazandığı ve 125 döngü sınırının etkisi. **Aynı motorda iki model** bölümünde Motor 069 örneği (RF 155,85 vs LSTM 233,32; gerçek 334). Hata analizi kartları (1–30 döngü: MAE 9,26 & 11/16 fazla tahmin riski; 125+ döngü: MAE 34,84) ve tek seferlik bağımsız final testi (**RMSE 25,59 / MAE 18,45**). |
| **3. Konuşmacı** | **6:30 – 10:00** *(3,5 dk)* | **3 · Motor inceleme** | Canlı demo: Motor 001, sensör `s_11`, 134. döngüden başlayarak (tahmin 65,5 döngü — izleme rengi) slider’ı 170. döngüye kaydırıp tahminin 29,0 döngüye düşüşünü ve göstergenin **kritik kırmızıya** geçişini gösterme. İsteğe bağlı olarak motor üzerindeki **Sunum** tuşuyla tam ekran oynatma. Alttaki kartlardan kapsam sınırları (tek çalışma koşulu, gerçek uçuşta kullanılmaz) ve sonraki adımlarla (asimetrik NASA kaybı, 30 pencereli/125 sınırlandırılmış LSTM, FD002–FD004) kapanış. |

## Sunum öncesi hızlı kontrol

1. Proje kökünde `streamlit run app.py` çalıştırın ve tarayıcıda açın.
2. Sağ üstten **Görünüm** menüsünü açıp projeksiyona en uygun **Renk paleti** ve **Sayfa arka planını** seçin.
3. **3 · Motor inceleme** sekmesinde Motor 001 / `s_11` / 134. döngü ve 170. döngü geçişini bir kez test edin.

**Jüri bunu neden yaptınız derse ne dersiniz?** Herkes kendi sekmesinden en az bir kararı veriyle savunmaya hazır olsun (ör. *Neden LSTM yerine Random Forest?*, *Test RMSE neden doğrulamadan düşük?*, *1–30 döngü bölgesindeki fazla tahmin riski ne anlama gelir?*).
