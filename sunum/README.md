# Turbofan RUL sunum provası

[PowerPoint sunumunu aç](Turbofan_RUL.pptx) · [Motor 69’u kodda izle](KOD_REHBERI.md) · [Uygulama ekranı](demo.png) · [Kurulum](../README.md)

Dokuz slaytın her birinde konuşmacı notları ve kaynaklar var. Üç grafik verilerini sunumun içinde taşır. Slayt 9’daki ekran görüntüsü, canlı demo açılamazsa kullanılabilir.

## Üç kişilik akış önerisi

İlk provada altı dakika hedefleyin. Sonraki turda bölümleri değiştirip aynı örnekleri farklı bir kişinin anlatmasını deneyin.

| Süre | Slayt | Anlatılacak konu |
| --- | --- | --- |
| 0–2 dakika | 1–3 | Motor 1’in 134. döngüsünde ne biliyoruz? 192 − 134 = 58 hesabıyla hedefi ve 14 sensörden gelen girdileri gösterin. |
| 2–4 dakika | 4–6 | Aynı motorun iki grupta yer almamasını, her motor için tek bir kesim seçimini ve Random Forest’ın neden seçildiğini açıklayın. LSTM’de 125 sınırının iki ölçütü nasıl farklı etkilediğini gösterin. |
| 4–6 dakika | 7–9 | Motor 69’da kalan ömrün neden zor tahmin edildiğini, tek seferlik test sonucunu ve canlı demoyu gösterin. FD001 kapsamının sınırlarıyla bitirin. |

## Canlı demo

Sunumdan önce proje klasöründe sanal ortamı etkinleştirin ve `python -m streamlit run app.py` çalıştırın. Üç örnek motor depoda hazır. Açıldıktan sonra tarayıcı sekmesini sunum boyunca açık tutun.

1. **Motor inceleme** sekmesinde Motor 001, sensör `s_11` ve 134. döngü ile başlayın. Tahmin 65,5 döngü, gerçek kalan süre 58 döngü. 170. döngüye geçince tahmin 29,0 olur. Bu motoru final modeli eğitimde gördü.
2. **Model sonuçları** sekmesinde **Aynı motorda iki model** bölümüne gidin. Motor 069 için 28. döngüde gerçek kalan süre 334, Random Forest tahmini 155,85, LSTM tahmini 233,32 döngü. İki model de bu motoru eğitimde görmedi. Bu tek örnekte LSTM daha yakın sonuç verdi.
3. 100 doğrulama motorunun tamamında Random Forest’ın RMSE değeri 36,69, LSTM’ninki 40,68 döngüydü. En düşük RMSE’yi veren Random Forest’ı seçtik. Bağımsız 100 test motorunda RMSE 25,59 ve MAE 18,45 döngü çıktı.

**Jüri bunu neden yaptınız derse ne dersiniz?** Herkes bir karar seçip veriyle gerekçelendirsin. Örneğin Motor 69’un 178,15 döngülük tahmin hatasının, model seçiminde kullanılan RMSE’ye nasıl yansıdığını [hata analizinden](../notebooks/04_hata_analizi.ipynb) gösterin.

<details>
<summary>Kapak çiziminin kaynağı ve üretim istemi</summary>

Temsili turbofan çizimi yerleşik OpenAI ImageGen aracıyla bu sunum için üretildi. Kaydedilen görsel [Turbofan_RUL.pptx](Turbofan_RUL.pptx) dosyasının ilk slaydında gömülüdür. Uygulama görüntüsü yerel Streamlit oturumundan alındı.

> Use case: productivity-visual. Create one textless square editorial illustration for the right half of a technical presentation on estimating the remaining life of a turbofan from sensor readings. A single large modern civil turbofan seen three-quarters from the front, the intake faces slightly to the left and the compact engine core recedes to the upper right. A precise cutaway in the upper right nacelle shows the compressor stages with subtle signs of wear. Suggest the passage of operating cycles by letting a few of the graphite fan blades gradually resolve into very fine teal engineering contour lines along their trailing edges. The intake dominates the composition. Keep the round fan, hub and almost all of the engine inside the central 88% of the square. Beautiful tactile printed technical illustration, meticulous ink contours and restrained halftone texture, warm silver metal, dark indigo shadows, petrol-blue and turquoise highlights on a full-bleed pale blue-gray paper background. Strong coherent silhouette, intentional daylight from upper left. No other machinery, no aircraft wing, no people, no text, letters, numbers, diagrams, labels, scale, chart, logos, watermark or border.

</details>
