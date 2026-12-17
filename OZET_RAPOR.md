# Haberlerin Duygu Analizi — Final Proje Özet Raporu

- **Öğrenci:** Simagül Biçer (363425017)
- **Ders:** Veri Bilimi ve Uygulamalı Makine Öğrenmesi
- **Veri Seti:** Türkçe Finans & BIST KAP Haberleri (`data/temiz_turkce_haberler.csv`)
  - Ham kayıt: 9681 | Temiz kayıt: 8431
  - Eğitim seti: 6816 (Orijinal: 6457 + Kurtarılan/Çoğunluk: 359)
  - Test seti (yalnızca el değmemiş orijinal kayıtlar): 1615
  - Sınıf dağılımı: {'Nötr': 4754, 'Olumlu': 2697, 'Olumsuz': 980}
  - İçerik güvenliği (+18 / Aile): {'Genel / Aile İçeriği': 8386, 'Hassas İçerik (+18)': 45}

## Modelleme ve Doğrulama Sonuçları

`FeatureUnion` (Kelime 1–2 gram + Karakter 3–4 gram `char_wb` TF-IDF) ve **5-katlı Stratified CV (`scoring="f1_macro"`)** ile elde edilen test sonuçları:

| Model | Accuracy | Macro-F1 | Weighted-F1 | Olumsuz Recall | 5-Katlı CV Macro-F1 | Train–Test Farkı |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes (Baz) | 0.6706 | 0.5740 | 0.6805 | 0.3790 | 0.6275 | 0.0837 |
| Complement Naive Bayes | 0.6570 | 0.5890 | 0.6651 | 0.5081 | 0.6256 | 0.0687 |
| Karar Ağacı (Dengeli) | 0.6793 | 0.5686 | 0.6684 | 0.4355 | 0.6313 | 0.1463 |
| KNN (Kosinüs) | 0.7474 | 0.6278 | 0.7442 | 0.3871 | 0.6667 | 0.3706 |

- **Seçilen En İyi Model:** **KNN (Kosinüs)** (`Test Macro-F1 = 0.6278`, `Accuracy = 0.7474`)
- **Kayıtlı Model Dosyaları:** `models/en_iyi_duygu_modeli.joblib`, `models/tum_modeller.joblib`
- **Grafikler:** `grafikler/` klasöründe 6 EDA grafiği, 3 Confusion Matrix ve 1 model karşılaştırma grafiği.
