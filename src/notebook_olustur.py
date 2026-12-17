import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_IPYNB = os.path.join(BASE_DIR, "haber_duygu_analizi.ipynb")


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


cells = [
    md_cell("""# Türkçe Haberlerin Duygu Analizi ve İçerik Güvenliği

- **Öğrenci:** Simagül Biçer (363425017)
- **Ders:** Veri Bilimi ve Uygulamalı Makine Öğrenmesi
- **Amaç:** Türkçe finans ve BIST KAP haber metinlerinin duygu tonunu (`Olumlu`, `Nötr`, `Olumsuz`) makine öğrenmesi ile sınıflandırmak ve bağımsız kural tabanlı bir katmanla `+18 / Hassas İçerik` vs. `Genel / Aile İçeriği` ayrımı yapmak.
- **Veri Kaynakları:** `aliemre2023/turkish-financial-sentiment-dataset` ve `finansai/kap-turkish-financial-sentiment`."""),

    md_cell("""## 1. Kütüphaneler ve Veri Yükleme

Bu bölümde temizlenmiş veri seti (`data/temiz_turkce_haberler.csv`), EDA özeti ve eğitilmiş model metrikleri yüklenir."""),

    code_cell("""import json
import os
import sys
import joblib
import pandas as pd
from IPython.display import Image, display

sys.path.insert(0, os.path.abspath("src"))
from metin_on_isleme import clean_turkish_text, icerik_guvenlik_siniflandir

df = pd.read_csv("data/temiz_turkce_haberler.csv", encoding="utf-8-sig")
with open("data/eda_ozet.json", "r", encoding="utf-8") as f:
    eda_ozet = json.load(f)
with open("models/proje_metrikleri.json", "r", encoding="utf-8") as f:
    proje_metrikleri = json.load(f)

print(f"Temiz veri boyutu: {df.shape}")
df[["text", "label", "etiket_kaynagi", "icerik_guvenlik"]].head()"""),

    md_cell("""## 2. Veri Temizliği, Çelişki Çözümü ve Sınıf Dağılımı

Ham veri setinde (`9.681` satır) aynı cümleye farklı etiketler verilen **558 çelişkili grup** tespit edilmiştir. Bu grupların tamamını silmek `Olumsuz` sınıfının büyük kısmını yok edeceği için 3 kademeli şeffaf bir çözüm uygulanmıştır:

1. **Çoğunluk Oyu (`cogunluk_oyu`):** Ham frekansta kesin çoğunluğu olan etiket korunur.
2. **Olumsuz Finans İpucu Doğrulaması (`olumsuz_kurtarilan`):** `Olumsuz` ↔ `Nötr` 1-1 eşitliğinde, tersine çeviren ifade (*"zarar azaldı"*, *"maliyet düştü"* gibi) bulunmayan açık olumsuz finans terimleri kurtarılır (**358 kayıt**).
3. **Belirsiz Kayıtları Çıkarma:** Hâlâ net olmayan gruplar eğitimden çıkarılır (**197 grup / 394 satır**).

Ayrıca **tarafsız değerlendirme** için `%20` test seti (`1.615` kayıt) **yalnızca el değmemiş `orijinal` kayıtlardan** seçilmiştir."""),

    code_cell("""print("--- EDA Özet İstatistikleri ---")
print(f"Ham kayıt                  : {eda_ozet['ham_kayit']}")
print(f"Normalize mükerrer silinen : {eda_ozet['mukerrer_silinen']}")
print(f"Kurtarılan Olumsuz         : {eda_ozet['celiski_olumsuz_kurtarilan']}")
print(f"Silinen belirsiz satır     : {eda_ozet['celiski_silinen']}")
print(f"Aykırı uzunluk silinen     : {eda_ozet['aykiri_silinen']}")
print(f"Nihai temiz kayıt          : {eda_ozet['temiz_kayit']}")
print("\\nSınıf dağılımı:")
print(df["label"].value_counts())
print("\\nEtiket kaynağı dağılımı:")
print(df["etiket_kaynagi"].value_counts())
print("\\nİçerik güvenliği (+18 / Aile) dağılımı:")
print(df["icerik_guvenlik"].value_counts())"""),

    md_cell("""## 3. Keşifçi Veri Analizi (EDA) Grafikleri

Önceden `src/adim3_eda.py` ile üretilen 6 Türkçe EDA grafiği aşağıda görüntülenir."""),

    code_cell("""eda_grafikleri = [
    "grafikler/01_sinif_dagilimi.png",
    "grafikler/02_kelime_uzunlugu_histogram.png",
    "grafikler/03_sinif_uzunluk_boxplot.png",
    "grafikler/04_kelime_karakter_scatter.png",
    "grafikler/05_ozellik_korelasyon_heatmap.png",
    "grafikler/06_sinif_ayirt_edici_kelimeler.png",
]
for yol in eda_grafikleri:
    if os.path.exists(yol):
        print(f"Grafik: {yol}")
        display(Image(filename=yol, width=760))"""),

    md_cell("""## 4. Modelleme ve 5-Katlı Stratified CV Sonuçları

Eklemeli Türkçe yapısına uygun **`FeatureUnion` (Kelime 1–2 gram + Karakter 3–4 gram `char_wb` TF-IDF)** kullanılarak dört algoritma **5-katlı Stratified Cross-Validation (`scoring="f1_macro"`)** ile optimize edilmiştir:

- `Multinomial Naive Bayes (Baz)`
- `Complement Naive Bayes`
- `Karar Ağacı (Dengeli)` (`class_weight="balanced"`)
- `KNN (Kosinüs)` (`metric="cosine"`)"""),

    code_cell("""model_tablo = pd.DataFrame([
    {
        "Model": m["model_adi"],
        "Accuracy": m["accuracy"],
        "Macro-F1": m["f1_macro"],
        "Weighted-F1": m["f1_weighted"],
        "Olumsuz Recall": m["olumsuz_recall"],
        "CV Macro-F1": m["cv_f1_macro"],
        "Train-Test Farkı": m["overfitting_farki"],
    }
    for m in proje_metrikleri["modeller"]
])
print(f"Seçilen En İyi Model: {proje_metrikleri['en_iyi_model']} (Test Macro-F1 = {proje_metrikleri['en_iyi_f1_macro']:.4f})")
model_tablo"""),

    md_cell("""## 5. Confusion Matrix ve Karşılaştırma Grafikleri"""),

    code_cell("""model_grafikleri = [
    "grafikler/10_model_karsilastirma.png",
    "grafikler/07_cm_complement_nb.png",
    "grafikler/08_cm_decision_tree.png",
    "grafikler/09_cm_knn.png",
]
for yol in model_grafikleri:
    if os.path.exists(yol):
        print(f"Grafik: {yol}")
        display(Image(filename=yol, width=680))"""),

    md_cell("""## 6. Hata Analizi (Yanlış Sınıflandırılan Örnekler)"""),

    code_cell("""hata_df = pd.DataFrame(proje_metrikleri.get("hata_analizi_ornekleri", []))
hata_df"""),

    md_cell("""## 7. Kayıtlı Model ile Canlı Tahmin ve İçerik Güvenliği Testi

Aşağıdaki hücrede eğitilmiş en iyi model (`models/en_iyi_duygu_modeli.joblib`) ve bağımsız kural tabanlı **`+18 / Hassas İçerik`** filtresi örnek başlıklar üzerinde test edilir."""),

    code_cell("""best_model = joblib.load("models/en_iyi_duygu_modeli.joblib")

ornek_haberler = [
    "Şirketin net kârı geçen yıla göre yüzde 25 artarak rekor seviyeye ulaştı.",
    "Şirket ağır zarar açıkladı, ortaklık aleyhine dava açıldı ve satışlar sert düştü.",
    "Yönetim kurulu olağan genel kurul toplantısını haftaya çarşamba günü gerçekleştirecek.",
    "Gece saatlerinde çıkan silahlı çatışma ve saldırıda iki kişi yaralandı.",
]

for metin in ornek_haberler:
    temiz = clean_turkish_text(metin)
    tahmin = best_model.predict([temiz])[0]
    guvenlik = icerik_guvenlik_siniflandir(metin)
    print(f"Metin    : {metin}")
    print(f"Tahmin   : {tahmin} | Güvenlik: {guvenlik['etiket']}")
    print("-" * 70)"""),

    md_cell("""## 8. Sınırlılıklar ve Gelecek Çalışmalar

- **Alan Sınırı:** Eğitim verisi yalnızca Türkçe finans ve BIST KAP haberlerinden oluşmaktadır; asayiş, spor veya hava durumu gibi alan dışı metinlerde tahmin güvenilirliği düşebilir. Web panelinde bu durum kullanıcıya şeffaf olarak uyarı şeklinde gösterilir.
- **İçerik Güvenliği Katmanı:** `+18 / Hassas İçerik` etiketi ML duygu modelinden bağımsız, kural tabanlı bir güvenlik filtresidir.
- **Gelecek Geliştirmeler:** Genel Türkçe haber veri setleri (ör. etiketlenmiş gündem/asayiş haberleri) eklenerek alan kapsamı genişletilebilir ve canlı RSS haber akışı entegre edilebilir."""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.15",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(OUT_IPYNB, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=2)

print(f"[OK] Jupyter Notebook oluşturuldu: {OUT_IPYNB}")