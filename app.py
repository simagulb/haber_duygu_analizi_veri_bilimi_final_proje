import json
import os
import re
import sys
import threading
import webbrowser
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from metin_on_isleme import clean_turkish_text, icerik_guvenlik_siniflandir, turkish_lower

MODEL_DIR = os.path.join(BASE_DIR, "models")
GRAFIK_DIR = os.path.join(BASE_DIR, "grafikler")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "en_iyi_duygu_modeli.joblib")
ALL_MODELS_PATH = os.path.join(MODEL_DIR, "tum_modeller.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "proje_metrikleri.json")
RAPOR_PATH = os.path.join(BASE_DIR, "OZET_RAPOR.md")

app = Flask(__name__, template_folder="templates", static_folder="static")

best_model = joblib.load(BEST_MODEL_PATH) if os.path.exists(BEST_MODEL_PATH) else None
all_models = joblib.load(ALL_MODELS_PATH) if os.path.exists(ALL_MODELS_PATH) else {}

with open(METRICS_PATH, "r", encoding="utf-8") as f:
    proje_metrikleri = json.load(f) if os.path.exists(METRICS_PATH) else {}

SINIF_SIRASI = ["Olumlu", "Nötr", "Olumsuz"]

_FINANS_TERIM_REGEX = re.compile(
    r"\b(şirket\w*|kâr\w*|kar\w*|zarar\w*|gelir\w*|satış\w*|hisse\w*|borsa\w*|"
    r"bist\w*|kap\b|yatırım\w*|ihracat\w*|üretim\w*|genel\s+kurul\w*|"
    r"yönetim\s+kurul\w*|temettü\w*|pay\w*|euro\w*|dolar\w*|lira\w*|tl\b|"
    r"milyon\w*|milyar\w*|yüzde\w*|faiz\w*|enflasyon\w*|kredi\w*|borç\w*|"
    r"ciro\w*|bilanço\w*|dava\w*|ortaklık\w*|fabrika\w*|sözleşme\w*|banka\w*|"
    r"ekonomi\w*|piyasa\w*|fiyat\w*|maliyet\w*)",
    flags=re.IGNORECASE,
)


def alan_disi_kontrol(ham_metin: str, guvenlik: dict) -> dict:
    norm = turkish_lower(ham_metin)
    finans_eslesme = bool(_FINANS_TERIM_REGEX.search(norm))
    if guvenlik.get("kod") == "hassas" and not finans_eslesme:
        return {
            "uyari_var": True,
            "mesaj": (
                "Alan Dışı (Out-of-Domain) Uyarısı: Bu metin asayiş/hassas içerik dili taşıyor. "
                "Duygu modeli yalnızca Türkçe Finans ve BIST KAP haberleriyle eğitildiği için "
                "buradaki duygu skoru güvenilir olmayabilir. '+18 / Hassas İçerik' etiketi ise "
                "ML modelinden bağımsız kural tabanlı güvenlik filtresi tarafından üretilir."
            ),
        }
    if not finans_eslesme:
        return {
            "uyari_var": True,
            "mesaj": (
                "Kapsam Notu: Girilen metinde finans veya kurumsal haber terimleri tespit edilmedi. "
                "Model Türkçe Finans & BIST KAP verisiyle eğitildiği için genel gündem metinlerinde "
                "duygu tahmini düşük güvenilirlikte olabilir."
            ),
        }
    return {"uyari_var": False, "mesaj": ""}


def olasilik_hesapla(model, temiz_metin: str) -> dict:
    """Modelin sınıf olasılıklarını yüzdelik sözlük olarak döndürür."""
    try:
        probs = model.predict_proba([temiz_metin])[0]
        classes = [str(c) for c in model.classes_]
        sonuc = {s: 0.0 for s in SINIF_SIRASI}
        for c, p in zip(classes, probs):
            if c in sonuc:
                sonuc[c] = round(float(p) * 100.0, 1)
        return sonuc
    except Exception:
        tahmin = str(model.predict([temiz_metin])[0])
        return {s: (100.0 if s == tahmin else 0.0) for s in SINIF_SIRASI}


def tek_haber_analiz(metin: str) -> dict:
    ham = str(metin).strip()
    temiz = clean_turkish_text(ham)
    girdi = temiz if temiz else ham.lower()

    ana_tahmin = str(best_model.predict([girdi])[0]) if best_model is not None else "Nötr"
    olasiliklar = olasilik_hesapla(best_model, girdi) if best_model is not None else {s: 0.0 for s in SINIF_SIRASI}
    guvenlik = icerik_guvenlik_siniflandir(ham)
    alan_uyarisi = alan_disi_kontrol(ham, guvenlik)

    model_kiyaslama = []
    for key, info in all_models.items():
        m = info["model"]
        t = str(m.predict([girdi])[0])
        p = olasilik_hesapla(m, girdi)
        model_kiyaslama.append({
            "key": key,
            "isim": info["isim"],
            "tahmin": t,
            "olasiliklar": p,
            "f1_macro": info.get("f1_macro", 0.0),
        })

    return {
        "girdi_metni": ham,
        "temizlenmis_metin": temiz,
        "duygu_sinifi": ana_tahmin,
        "olasiliklar": olasiliklar,
        "guven_skoru": olasiliklar.get(ana_tahmin, 0.0),
        "icerik_guvenlik": guvenlik,
        "alan_uyarisi": alan_uyarisi,
        "egitim_alani": "Türkçe Finans & BIST KAP",
        "en_iyi_model": proje_metrikleri.get("en_iyi_model", "KNN (Kosinüs)"),
        "model_kiyaslama": model_kiyaslama,
    }


@app.route("/", methods=["GET"])
def ana_sayfa():
    return render_template("index.html", metrikler=proje_metrikleri)


@app.route("/grafikler/<path:filename>", methods=["GET"])
def grafik_getir(filename):
    return send_from_directory(GRAFIK_DIR, filename)


@app.route("/api/metrikler", methods=["GET"])
def api_metrikler():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"hata": "Metrik dosyası bulunamadı."}), 404


@app.route("/api/rapor", methods=["GET"])
def api_rapor():
    if os.path.exists(RAPOR_PATH):
        with open(RAPOR_PATH, "r", encoding="utf-8") as f:
            return jsonify({"icerik": f.read()})
    return jsonify({"icerik": "Rapor dosyası henüz oluşturulmadı."})


@app.route("/api/tahmin", methods=["POST"])
def api_tahmin():
    if best_model is None:
        return jsonify({"hata": "Model bulunamadı. Önce Adım 4 çalıştırılmalıdır."}), 500
    veri = request.get_json(silent=True) or {}
    metin = str(veri.get("text", "")).strip()
    if not metin:
        return jsonify({"hata": "Lütfen 'text' alanında bir haber metni gönderin."}), 400
    return jsonify(tek_haber_analiz(metin))


@app.route("/api/toplu-tahmin", methods=["POST"])
def api_toplu_tahmin():
    if best_model is None:
        return jsonify({"hata": "Model bulunamadı."}), 500
    veri = request.get_json(silent=True) or {}
    satirlar = veri.get("texts", [])
    if not isinstance(satirlar, list) or not satirlar:
        return jsonify({"hata": "Lütfen analiz edilecek en az bir haber satırı girin."}), 400

    sonuclar = []
    ozet = {"Olumlu": 0, "Nötr": 0, "Olumsuz": 0, "hassas": 0}
    for s in satirlar[:50]:
        temiz_s = str(s).strip()
        if not temiz_s:
            continue
        r = tek_haber_analiz(temiz_s)
        sonuclar.append({
            "metin": temiz_s,
            "duygu_sinifi": r["duygu_sinifi"],
            "guven_skoru": r["guven_skoru"],
            "guvenlik_etiket": r["icerik_guvenlik"]["etiket"],
            "guvenlik_kod": r["icerik_guvenlik"]["kod"],
            "alan_uyarisi_var": r["alan_uyarisi"]["uyari_var"],
        })
        if r["duygu_sinifi"] in ozet:
            ozet[r["duygu_sinifi"]] += 1
        if r["icerik_guvenlik"]["kod"] == "hassas":
            ozet["hassas"] += 1

    return jsonify({"toplam": len(sonuclar), "ozet": ozet, "sonuclar": sonuclar})


if __name__ == "__main__":
    url = "http://127.0.0.1:5000"
    print(f"Web paneli açılıyor: {url}")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=5000, debug=False)