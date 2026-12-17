import os
import json
import time
import shutil
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
GRAFIK_DIR = os.path.join(BASE_DIR, "grafikler")
OLD_CACHE_DIR = os.path.join(BASE_DIR, "_cache_tfidf")

IN_CSV = os.path.join(DATA_DIR, "temiz_turkce_haberler.csv")
EDA_JSON = os.path.join(DATA_DIR, "eda_ozet.json")
OUT_BEST_MODEL = os.path.join(MODEL_DIR, "en_iyi_duygu_modeli.joblib")
OUT_ALL_MODELS = os.path.join(MODEL_DIR, "tum_modeller.joblib")
OUT_METRICS_JSON = os.path.join(MODEL_DIR, "proje_metrikleri.json")
OUT_RAPOR = os.path.join(BASE_DIR, "OZET_RAPOR.md")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(GRAFIK_DIR, exist_ok=True)

SINIF_SIRASI = ["Olumlu", "Nötr", "Olumsuz"]
plt.rcParams["font.family"] = "DejaVu Sans"


def tfidf_union_olustur(word_max: int = 4000, char_max: int = 4000) -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=word_max,
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32,
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            max_features=char_max,
            min_df=3,
            sublinear_tf=True,
            dtype=np.float32,
        )),
    ])


def confusion_matrix_kaydet(y_true, y_pred, baslik: str, dosya_adi: str, cmap: str = "Blues"):
    cm = confusion_matrix(y_true, y_pred, labels=SINIF_SIRASI)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=SINIF_SIRASI,
        yticklabels=SINIF_SIRASI,
        linewidths=0.6,
        linecolor="#e2e8f0",
        ax=ax,
    )
    ax.set_title(baslik, fontsize=12, fontweight="bold")
    ax.set_xlabel("Tahmin Edilen Sınıf")
    ax.set_ylabel("Gerçek Sınıf")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_DIR, dosya_adi), dpi=150)
    plt.close()


def degerlendir_model(isim: str, estimator, X_train, y_train, X_test, y_test, cv_best_f1: float, best_params: dict) -> dict:
    y_train_pred = estimator.predict(X_train)
    y_test_pred = estimator.predict(X_test)

    train_f1_macro = float(f1_score(y_train, y_train_pred, average="macro", zero_division=0))
    test_acc = float(accuracy_score(y_test, y_test_pred))
    test_prec_macro = float(precision_score(y_test, y_test_pred, average="macro", zero_division=0))
    test_rec_macro = float(recall_score(y_test, y_test_pred, average="macro", zero_division=0))
    test_f1_macro = float(f1_score(y_test, y_test_pred, average="macro", zero_division=0))
    test_f1_weighted = float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0))

    rapor_dict = classification_report(
        y_test, y_test_pred, labels=SINIF_SIRASI, output_dict=True, zero_division=0
    )
    olumsuz_recall = float(rapor_dict["Olumsuz"]["recall"])
    olumsuz_f1 = float(rapor_dict["Olumsuz"]["f1-score"])

    return {
        "model_adi": isim,
        "accuracy": round(test_acc, 4),
        "precision_macro": round(test_prec_macro, 4),
        "recall_macro": round(test_rec_macro, 4),
        "f1_macro": round(test_f1_macro, 4),
        "f1_weighted": round(test_f1_weighted, 4),
        "olumsuz_recall": round(olumsuz_recall, 4),
        "olumsuz_f1": round(olumsuz_f1, 4),
        "cv_f1_macro": round(float(cv_best_f1), 4),
        "train_f1_macro": round(train_f1_macro, 4),
        "overfitting_farki": round(train_f1_macro - test_f1_macro, 4),
        "en_iyi_parametreler": {
            k: (None if v is None else str(v) if not isinstance(v, (int, float, bool)) else v)
            for k, v in best_params.items()
        },
        "sinif_bazli": {
            s: {
                "precision": round(float(rapor_dict[s]["precision"]), 4),
                "recall": round(float(rapor_dict[s]["recall"]), 4),
                "f1": round(float(rapor_dict[s]["f1-score"]), 4),
                "support": int(rapor_dict[s]["support"]),
            }
            for s in SINIF_SIRASI
        },
        "y_test_pred": y_test_pred,
    }


def main():
    t0 = time.time()

    if os.path.exists(OLD_CACHE_DIR):
        shutil.rmtree(OLD_CACHE_DIR, ignore_errors=True)

    print("========== ADIM 4 (GÜNCEL): MODELLEME VE OPTİMİZASYON ==========", flush=True)
    df = pd.read_csv(IN_CSV, encoding="utf-8-sig").dropna(subset=["clean_text", "label"]).copy()

    # Tarafsız değerlendirme: %20 test seti YALNIZCA el değmemiş 'orijinal' kayıtlardan seçilir
    if "etiket_kaynagi" in df.columns:
        df_orig = df[df["etiket_kaynagi"] == "orijinal"].copy()
        df_extra = df[df["etiket_kaynagi"] != "orijinal"].copy()
    else:
        df_orig = df.copy()
        df_extra = df.iloc[0:0].copy()

    X_orig = df_orig["clean_text"].astype(str).to_numpy(dtype=object)
    y_orig = df_orig["label"].astype(str).to_numpy(dtype=object)

    X_tr_orig, X_test, y_tr_orig, y_test = train_test_split(
        X_orig, y_orig, test_size=0.20, stratify=y_orig, random_state=42
    )

    if len(df_extra) > 0:
        X_extra = df_extra["clean_text"].astype(str).to_numpy(dtype=object)
        y_extra = df_extra["label"].astype(str).to_numpy(dtype=object)
        X_train = np.concatenate([X_tr_orig, X_extra])
        y_train = np.concatenate([y_tr_orig, y_extra])
    else:
        X_train, y_train = X_tr_orig, y_tr_orig

    print(
        f"Eğitim seti: {len(X_train)} (Orijinal: {len(X_tr_orig)} + Kurtarılan/Çoğunluk: {len(df_extra)}) "
        f"| Test seti (yalnızca orijinal): {len(X_test)}",
        flush=True,
    )

    # Sızıntısız 5-katlı Stratified CV TF-IDF matrislerini RAM'de bir kez hazırla
    print("\n[1/5] 5-katlı CV TF-IDF matrisleri RAM'de hazırlanıyor...", flush=True)
    t_vec = time.time()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_data = []
    for fold_i, (tr_idx, va_idx) in enumerate(cv.split(X_train, y_train), start=1):
        vec_fold = tfidf_union_olustur(4000, 4000)
        X_tr_v = vec_fold.fit_transform(X_train[tr_idx])
        X_va_v = vec_fold.transform(X_train[va_idx])
        cv_data.append((X_tr_v, y_train[tr_idx], X_va_v, y_train[va_idx]))
        print(f"  -> Katman {fold_i}/5 hazır ({time.time() - t_vec:.1f} sn)", flush=True)

    final_vec = tfidf_union_olustur(4000, 4000)
    X_train_full = final_vec.fit_transform(X_train)
    X_test_full = final_vec.transform(X_test)
    print(f"  -> Final TF-IDF boyutu: {X_train_full.shape} (Toplam: {time.time() - t_vec:.1f} sn)", flush=True)

    def en_iyi_modeli_sec(param_list, model_builder):
        best_score = -1.0
        best_params = None
        for params in param_list:
            fold_scores = []
            for X_tr_v, y_tr_v, X_va_v, y_va_v in cv_data:
                clf = model_builder(params)
                clf.fit(X_tr_v, y_tr_v)
                pred_va = clf.predict(X_va_v)
                fold_scores.append(f1_score(y_va_v, pred_va, average="macro", zero_division=0))
            mean_f1 = float(np.mean(fold_scores))
            if mean_f1 > best_score:
                best_score = mean_f1
                best_params = params
        final_clf = model_builder(best_params)
        final_clf.fit(X_train_full, y_train)
        return final_clf, best_score, best_params

    deneyler = [
        {
            "key": "multinomial_nb",
            "isim": "Multinomial Naive Bayes (Baz)",
            "sira": "2/5",
            "params": [{"alpha": a} for a in (0.1, 0.3, 0.5, 1.0)],
            "builder": lambda p: MultinomialNB(alpha=p["alpha"]),
            "cm_file": None,
            "cmap": "Blues",
        },
        {
            "key": "complement_nb",
            "isim": "Complement Naive Bayes",
            "sira": "3/5",
            "params": [{"alpha": a, "norm": n} for a in (0.1, 0.3, 0.5, 1.0) for n in (False, True)],
            "builder": lambda p: ComplementNB(alpha=p["alpha"], norm=p["norm"]),
            "cm_file": "07_cm_complement_nb.png",
            "cmap": "Blues",
        },
        {
            "key": "decision_tree",
            "isim": "Karar Ağacı (Dengeli)",
            "sira": "4/5",
            "params": [
                {"max_depth": md, "min_samples_leaf": ms, "ccp_alpha": ccp}
                for md in (12, 24)
                for ms in (3, 7)
                for ccp in (0.0, 0.0005)
            ],
            "builder": lambda p: DecisionTreeClassifier(
                class_weight="balanced",
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                ccp_alpha=p["ccp_alpha"],
                random_state=42,
            ),
            "cm_file": "08_cm_decision_tree.png",
            "cmap": "Greens",
        },
        {
            "key": "knn",
            "isim": "KNN (Kosinüs)",
            "sira": "5/5",
            "params": [{"n_neighbors": k, "weights": w} for k in (5, 9, 15) for w in ("uniform", "distance")],
            "builder": lambda p: KNeighborsClassifier(
                n_neighbors=p["n_neighbors"],
                weights=p["weights"],
                metric="cosine",
                algorithm="brute",
            ),
            "cm_file": "09_cm_knn.png",
            "cmap": "Purples",
        },
    ]

    sonuclar = []
    kayitli_modeller = {}
    hata_ornekleri = []

    for d in deneyler:
        print(f"\n[{d['sira']}] {d['isim']} eğitiliyor ({len(d['params'])} aday x 5 katman)...", flush=True)
        t_m = time.time()
        final_clf, cv_best_f1, best_params = en_iyi_modeli_sec(d["params"], d["builder"])
        elapsed = time.time() - t_m

        pipe_model = Pipeline([
            ("vec", final_vec),
            ("clf", final_clf),
        ])

        metrik = degerlendir_model(
            d["isim"], final_clf, X_train_full, y_train, X_test_full, y_test, cv_best_f1, best_params
        )
        metrik["key"] = d["key"]
        metrik["egitim_suresi_sn"] = round(elapsed, 2)

        y_pred_list = metrik.pop("y_test_pred")
        if d["cm_file"]:
            confusion_matrix_kaydet(
                y_test, y_pred_list,
                f"Confusion Matrix — {d['isim']}",
                d["cm_file"],
                cmap=d["cmap"],
            )

        if d["key"] in ("complement_nb", "decision_tree", "knn"):
            kayitli_modeller[d["key"]] = {
                "isim": d["isim"],
                "model": pipe_model,
                "f1_macro": metrik["f1_macro"],
            }

        sonuclar.append((metrik, y_pred_list, pipe_model))
        print(
            f"  -> Süre: {elapsed:.1f} sn | CV Macro-F1: {metrik['cv_f1_macro']:.4f} | "
            f"Test Macro-F1: {metrik['f1_macro']:.4f} | Acc: {metrik['accuracy']:.4f} | "
            f"Olumsuz Recall: {metrik['olumsuz_recall']:.4f} | Train-Test Farkı: {metrik['overfitting_farki']:.4f}",
            flush=True,
        )
        print(f"  -> En iyi parametreler: {best_params}", flush=True)

    sonuclar_sirali = sorted(sonuclar, key=lambda x: x[0]["f1_macro"], reverse=True)
    en_iyi_metrik, en_iyi_pred, en_iyi_model = sonuclar_sirali[0]

    test_idx_df = pd.DataFrame({
        "clean_text": X_test,
        "gercek": y_test,
        "tahmin": en_iyi_pred,
    })
    yanlis_df = test_idx_df[test_idx_df["gercek"] != test_idx_df["tahmin"]].head(8)
    for _, row in yanlis_df.iterrows():
        hata_ornekleri.append({
            "metin": str(row["clean_text"])[:160],
            "gercek": str(row["gercek"]),
            "tahmin": str(row["tahmin"]),
        })

    joblib.dump(en_iyi_model, OUT_BEST_MODEL)
    joblib.dump(kayitli_modeller, OUT_ALL_MODELS)

    metrik_listesi = [x[0] for x in sonuclar]
    isimler = [m["model_adi"] for m in metrik_listesi]
    f1_macro_vals = [m["f1_macro"] for m in metrik_listesi]
    olumsuz_rec_vals = [m["olumsuz_recall"] for m in metrik_listesi]
    acc_vals = [m["accuracy"] for m in metrik_listesi]

    x_pos = np.arange(len(isimler))
    genislik = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=150)
    ax.bar(x_pos - genislik, acc_vals, width=genislik, label="Accuracy", color="#2563eb")
    ax.bar(x_pos, f1_macro_vals, width=genislik, label="Macro-F1", color="#16a34a")
    ax.bar(x_pos + genislik, olumsuz_rec_vals, width=genislik, label="Olumsuz Recall", color="#dc2626")
    for idx, (a, f, r) in enumerate(zip(acc_vals, f1_macro_vals, olumsuz_rec_vals)):
        ax.text(idx - genislik, a + 0.012, f"{a:.2f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(idx, f + 0.012, f"{f:.2f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(idx + genislik, r + 0.012, f"{r:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(isimler, rotation=10, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Skor")
    ax.set_title("Model Performans Karşılaştırması (Orijinal Test Seti)", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_DIR, "10_model_karsilastirma.png"), dpi=150)
    plt.close()

    eda_ozet = {}
    if os.path.exists(EDA_JSON):
        with open(EDA_JSON, "r", encoding="utf-8") as f:
            eda_ozet = json.load(f)

    proje_metrikleri = {
        "ogrenci": "Simagül Biçer",
        "numara": "363425017",
        "egitim_sayisi": int(len(X_train)),
        "egitim_orijinal_sayisi": int(len(X_tr_orig)),
        "egitim_kurtarilan_sayisi": int(len(df_extra)),
        "test_sayisi": int(len(X_test)),
        "en_iyi_model": en_iyi_metrik["model_adi"],
        "en_iyi_model_key": en_iyi_metrik["key"],
        "en_iyi_f1_macro": en_iyi_metrik["f1_macro"],
        "eda": eda_ozet,
        "modeller": metrik_listesi,
        "hata_analizi_ornekleri": hata_ornekleri,
        "toplam_sure_sn": round(time.time() - t0, 1),
    }
    with open(OUT_METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(proje_metrikleri, f, ensure_ascii=False, indent=2)

    satirlar_md = []
    for m in metrik_listesi:
        satirlar_md.append(
            f"| {m['model_adi']} | {m['accuracy']:.4f} | {m['f1_macro']:.4f} | "
            f"{m['f1_weighted']:.4f} | {m['olumsuz_recall']:.4f} | {m['cv_f1_macro']:.4f} | {m['overfitting_farki']:.4f} |"
        )
    tablo_md = "\n".join(satirlar_md)

    rapor_icerik = f"""# Haberlerin Duygu Analizi — Final Proje Özet Raporu

- **Öğrenci:** Simagül Biçer (363425017)
- **Ders:** Veri Bilimi ve Uygulamalı Makine Öğrenmesi
- **Veri Seti:** Türkçe Finans & BIST KAP Haberleri (`data/temiz_turkce_haberler.csv`)
  - Ham kayıt: {eda_ozet.get('ham_kayit', '-')} | Temiz kayıt: {eda_ozet.get('temiz_kayit', len(df))}
  - Eğitim seti: {len(X_train)} (Orijinal: {len(X_tr_orig)} + Kurtarılan/Çoğunluk: {len(df_extra)})
  - Test seti (yalnızca el değmemiş orijinal kayıtlar): {len(X_test)}
  - Sınıf dağılımı: {eda_ozet.get('sinif_dagilimi', {})}
  - İçerik güvenliği (+18 / Aile): {eda_ozet.get('icerik_guvenlik_dagilimi', {})}

## Modelleme ve Doğrulama Sonuçları

`FeatureUnion` (Kelime 1–2 gram + Karakter 3–4 gram `char_wb` TF-IDF) ve **5-katlı Stratified CV (`scoring="f1_macro"`)** ile elde edilen test sonuçları:

| Model | Accuracy | Macro-F1 | Weighted-F1 | Olumsuz Recall | 5-Katlı CV Macro-F1 | Train–Test Farkı |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{tablo_md}

- **Seçilen En İyi Model:** **{en_iyi_metrik['model_adi']}** (`Test Macro-F1 = {en_iyi_metrik['f1_macro']:.4f}`, `Accuracy = {en_iyi_metrik['accuracy']:.4f}`)
- **Kayıtlı Model Dosyaları:** `models/en_iyi_duygu_modeli.joblib`, `models/tum_modeller.joblib`
- **Grafikler:** `grafikler/` klasöründe 6 EDA grafiği, 3 Confusion Matrix ve 1 model karşılaştırma grafiği.
"""
    with open(OUT_RAPOR, "w", encoding="utf-8") as f:
        f.write(rapor_icerik)

    print("\n================ ADIM 4 ÖZET ================", flush=True)
    print(f"En iyi model       : {en_iyi_metrik['model_adi']} (Test Macro-F1={en_iyi_metrik['f1_macro']:.4f})", flush=True)
    print(f"Kaydedilen modeller: {OUT_BEST_MODEL} ve {OUT_ALL_MODELS}", flush=True)
    print(f"Metrik JSON        : {OUT_METRICS_JSON}", flush=True)
    print(f"Özet Rapor         : {OUT_RAPOR}", flush=True)
    print(f"Toplam süre        : {time.time() - t0:.1f} sn", flush=True)


if __name__ == "__main__":
    main()