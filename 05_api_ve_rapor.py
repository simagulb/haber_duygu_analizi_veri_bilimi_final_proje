import os
import re
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "en_iyi_duygu_modeli.joblib")
csv_path = os.path.join(base_dir, "haber_duygu_veriseti.csv")
rapor_path = os.path.join(base_dir, "OZET_RAPOR.md")

stop_words = set(ENGLISH_STOP_WORDS)

def clean_news_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [w for w in text.split() if len(w) > 1 and w not in stop_words]
    return " ".join(tokens)

# 1. Özet rapor dosyasını oluştur
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8").dropna(subset=["label", "text"])
    dagilim = df["label"].astype(str).str.lower().value_counts().to_dict()
    rapor_icerik = f"""# Haberlerin Duygu Analizi — Final Proje Özet Raporu

- **Öğrenci:** Simagül Biçer (363425017)[cite: 25]
- **Veri Seti:** Financial PhraseBank (`haber_duygu_veriseti.csv`) — Toplam {len(df)} kayıt
- **Sınıf Dağılımı:** {dagilim}
- **Ön İşleme & Sızıntı Kontrolü:** Eksik/tekrar eden kayıtlar temizlendi; metinler küçük harf, noktalama/sayı ve stop-words temizliğinden geçirildi. TF-IDF ve modeller eğitim seti (`X_train`) üzerinde `fit` edilerek veri sızıntısı önlendi[cite: 18, 25].
- **Karşılaştırılan Algoritmalar:** Naive Bayes (`MultinomialNB`), Karar Ağacı (`DecisionTreeClassifier`) ve KNN (`KNeighborsClassifier`)[cite: 25].
- **Doğrulama & Optimizasyon:** 5-Katlı Stratified Cross-Validation, Confusion Matrix, Precision/Recall/F1 metrikleri ve `GridSearchCV` ile hiperparametre optimizasyonu uygulandı; en iyi model `en_iyi_duygu_modeli.joblib` olarak kaydedildi[cite: 18, 25].
- **API Kullanımı:** `POST /tahmin` uç noktasına `{{"text": "Haber başlığı veya metni"}}` JSON gövdesi gönderilerek duygu sınıfı tahmini alınır[cite: 25].
"""
    with open(rapor_path, "w", encoding="utf-8") as f:
        f.write(rapor_icerik)
    print(f"Özet rapor oluşturuldu: {rapor_path}")

# 2. Basit Tahmin API (Flask)
app = Flask(__name__)
model = joblib.load(model_path) if os.path.exists(model_path) else None

@app.route("/tahmin", methods=["POST"])
def tahmin_et():
    if model is None:
        return jsonify({"hata": "Önce 04_degerlendirme_iyilestirme.py çalıştırılıp model kaydedilmelidir."}), 400
    veri = request.get_json(silent=True) or {}
    haber_metni = veri.get("text", "")
    if not str(haber_metni).strip():
        return jsonify({"hata": "Lütfen 'text' alanında bir haber metni gönderin."}), 400
    temiz_metin = clean_news_text(haber_metni)
    tahmin = model.predict([temiz_metin])[0]
    return jsonify({
        "girdi_metni": haber_metni,
        "temizlenmis_metin": temiz_metin,
        "duygu_sinifi": tahmin
    })

if __name__ == "__main__":
    print("API çalışıyor: http://127.0.0.1:5000/tahmin")
    app.run(host="127.0.0.1", port=5000, debug=False)