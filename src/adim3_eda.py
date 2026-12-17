import os
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer

from metin_on_isleme import clean_turkish_text, icerik_guvenlik_siniflandir, turkish_lower

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
GRAFIK_DIR = os.path.join(BASE_DIR, "grafikler")
IN_CSV = os.path.join(DATA_DIR, "turkce_haber_veriseti.csv")
OUT_CSV = os.path.join(DATA_DIR, "temiz_turkce_haberler.csv")
OUT_JSON = os.path.join(DATA_DIR, "eda_ozet.json")

os.makedirs(GRAFIK_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"

RENK_PALETI = {
    "Olumlu": "#16a34a",
    "Nötr": "#4f46e5",
    "Olumsuz": "#dc2626",
}
SINIF_SIRASI = ["Olumlu", "Nötr", "Olumsuz"]

# "zarar azaldı", "maliyet düştü", "düşüş durdu" gibi olumsuzluğu tersine çeviren ifadeler
_REVERSAL_REGEX = re.compile(
    r"\b(?:zarar\w*|kayıp\w*|kayb\w*|borç\w*|borc\w*|maliyet\w*|gider\w*|enflasyon\w*)"
    r"\s+(?:\S+\s+){0,1}(?:azaldı\w*|düştü\w*|geriledi\w*|kapandı\w*|giderildi\w*|azaltıldı\w*|düşürüldü\w*)\b"
    r"|\b(?:düşüş\w*|gerileme\w*|kriz\w*|zarar\w*)\s+(?:durdu\w*|sona\s+erdi\w*|yavaşladı\w*)\b",
    flags=re.IGNORECASE,
)

# Yalnızca (Olumsuz, Nötr) 1-1 eşitliğinde kurtarma amacıyla kullanılan açık olumsuz finans belirteçleri
_NEG_CUE_REGEX = re.compile(
    r"\b(?:"
    r"düştü\w*|düşüş\w*|düşür\w*|geriledi\w*|gerileme\w*|"
    r"zarar\w*|kayıp\w*|kaybı\w*|kaybet\w*|"
    r"iptal\w*|geçersiz\w*|iflas\w*|konkordato\w*|temerrüt\w*|haciz\w*|"
    r"küçül\w*|daraldı\w*|daralma\w*|"
    r"işten\s+çıkar\w*|işine\s+son\b|durduruldu\w*|durdur\w*|kapatıldı\w*|kapattı\w*|"
    r"çöktü\w*|çakıldı\w*|eridi\w*|bozuldu\w*|bozulmuş\w*|"
    r"olumsuz\w*|negatif\w*|zayıfladı\w*|kötüleş\w*|yavaşladı\w*|"
    r"aksama\w*|gecikti\w*|ceza\w*|grev\w*|kesinti\w*|"
    r"azaldı\w*|azalış\w*|azalma\w*|"
    r"aleyhine\s+dava\w*|ortaklık\s+aleyhine\b"
    r")",
    flags=re.IGNORECASE,
)


def olumsuz_ipucu_bul(text: str) -> str | None:
    norm = turkish_lower(text)
    norm = re.sub(r"['’]", "", norm)
    # Olumsuzluğu tersine çeviren öbekleri maskelemeden önce temizle
    norm = _REVERSAL_REGEX.sub(" ", norm)
    m = _NEG_CUE_REGEX.search(norm)
    return m.group(0) if m else None


def sayisal_ozellik_ekle(df: pd.DataFrame) -> pd.DataFrame:
    metin_s = df["text"].astype(str)
    df["char_len"] = metin_s.str.len()
    df["word_count"] = metin_s.str.split().str.len()
    df["avg_word_len"] = df["char_len"] / df["word_count"].replace(0, 1)
    df["uppercase_count"] = metin_s.apply(lambda x: sum(1 for c in x if c.isupper()))
    df["punct_count"] = metin_s.apply(lambda x: len(re.findall(r"[^\w\s]", x)))
    df["digit_count"] = metin_s.apply(lambda x: sum(1 for c in x if c.isdigit()))
    return df


def celiskileri_coz(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Aynı clean_text'e birden fazla farklı etiket geldiğinde:
    1) Ham frekansta kesin çoğunluk varsa çoğunluk etiketini alır ('cogunluk_oyu').
    2) (Olumsuz, Nötr) 1-1 eşitliğinde açık olumsuz finans belirteci varsa Olumsuz'u kurtarır ('olumsuz_kurtarilan').
    3) Kalan belirsiz grupları güvenli biçimde çıkarır.
    """
    raw_counts = df.groupby(["clean_text", "label"]).size()
    # Her (clean_text, label) için ilk temsilci satırı tut
    rep_df = df.drop_duplicates(subset=["clean_text", "label"]).copy()
    mukerrer_silinen = len(df) - len(rep_df)

    grouped = rep_df.groupby("clean_text", sort=False)

    secilen_satirlar = []
    cogunluk_grup = 0
    kurtarilan_grup = 0
    silinen_grup = 0
    silinen_satir = 0
    toplam_celiskili_grup = 0
    kaynak_kurtarilan = {}
    kaynak_silinen = {}
    kurtarilan_ornekler = []
    silinen_ornekler = []

    for key, grp in grouped:
        if len(grp) == 1:
            row = grp.iloc[0].to_dict()
            row["etiket_kaynagi"] = "orijinal"
            secilen_satirlar.append(row)
            continue

        toplam_celiskili_grup += 1
        etiketler = list(grp["label"].values)
        sayimlar = {lbl: int(raw_counts.loc[(key, lbl)]) for lbl in etiketler}
        max_cnt = max(sayimlar.values())
        liderler = [lbl for lbl, cnt in sayimlar.items() if cnt == max_cnt]

        # 1) Kesin çoğunluk oyu
        if len(liderler) == 1:
            secilen_lbl = liderler[0]
            row = grp[grp["label"] == secilen_lbl].iloc[0].to_dict()
            row["etiket_kaynagi"] = "cogunluk_oyu"
            secilen_satirlar.append(row)
            cogunluk_grup += 1
            continue

        # 2) (Olumsuz, Nötr) eşitliğinde açık olumsuz finans belirteci kontrolü
        if set(etiketler) == {"Olumsuz", "Nötr"}:
            neg_row = grp[grp["label"] == "Olumsuz"].iloc[0]
            ipucu = olumsuz_ipucu_bul(str(neg_row["text"]))
            if ipucu:
                row = neg_row.to_dict()
                row["etiket_kaynagi"] = "olumsuz_kurtarilan"
                secilen_satirlar.append(row)
                kurtarilan_grup += 1
                k = str(row.get("kaynak", "bilinmiyor"))
                kaynak_kurtarilan[k] = kaynak_kurtarilan.get(k, 0) + 1
                if len(kurtarilan_ornekler) < 5:
                    kurtarilan_ornekler.append((ipucu, k, str(row["text"])[:115]))
                continue

        # 3) Belirsiz çelişkiyi çıkar
        silinen_grup += 1
        silinen_satir += len(grp)
        k = str(grp.iloc[0].get("kaynak", "bilinmiyor"))
        kaynak_silinen[k] = kaynak_silinen.get(k, 0) + 1
        if len(silinen_ornekler) < 3:
            silinen_ornekler.append((etiketler, k, str(grp.iloc[0]["text"])[:115]))

    out_df = pd.DataFrame(secilen_satirlar).reset_index(drop=True)
    bilgi = {
        "mukerrer_silinen": int(mukerrer_silinen),
        "celiski_toplam_grup": int(toplam_celiskili_grup),
        "celiski_cogunluk_cozulen": int(cogunluk_grup),
        "celiski_olumsuz_kurtarilan": int(kurtarilan_grup),
        "celiski_silinen_grup": int(silinen_grup),
        "celiski_silinen": int(silinen_satir),
        "kaynak_kurtarilan": kaynak_kurtarilan,
        "kaynak_silinen_grup": kaynak_silinen,
        "kurtarilan_ornekler": kurtarilan_ornekler,
        "silinen_ornekler": silinen_ornekler,
    }
    return out_df, bilgi


def main():
    print("========== ADIM 3 (GÜNCEL): VERİ TEMİZLİĞİ VE EDA ==========", flush=True)
    df_ham = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    ham_sayisi = len(df_ham)
    print(f"1. Ham kayıt sayısı                          : {ham_sayisi}")

    # Eksik ve boş veri temizliği
    df = df_ham.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0].copy()
    eksik_silinen = ham_sayisi - len(df)
    print(f"2. Eksik/boş silinen                         : {eksik_silinen}")

    # Ortak Türkçe ön işleme + Hassas İçerik (+18 / Aile) etiketi
    df["clean_text"] = df["text"].apply(clean_turkish_text)
    bos_temiz = int((df["clean_text"].str.len() == 0).sum())
    df = df[df["clean_text"].str.len() > 0].copy()
    print(f"3. Temizlik sonrası boş kalan silinen        : {bos_temiz}")

    df["icerik_guvenlik"] = df["text"].apply(lambda x: icerik_guvenlik_siniflandir(x)["etiket"])

    # Normalize mükerrer + 3 kademeli çelişki çözümü
    df, celiski_bilgi = celiskileri_coz(df)
    print(f"4. Normalize mükerrer silinen                : {celiski_bilgi['mukerrer_silinen']}")
    print(f"5. Toplam çelişkili grup                     : {celiski_bilgi['celiski_toplam_grup']}")
    print(f"   - Çoğunluk oyuyla çözülen grup            : {celiski_bilgi['celiski_cogunluk_cozulen']}")
    print(f"   - İpucu doğrulamasıyla kurtarılan Olumsuz : {celiski_bilgi['celiski_olumsuz_kurtarilan']} {celiski_bilgi['kaynak_kurtarilan']}")
    print(f"   - Belirsiz kaldığı için silinen grup/satır: {celiski_bilgi['celiski_silinen_grup']} / {celiski_bilgi['celiski_silinen']} {celiski_bilgi['kaynak_silinen_grup']}")

    print("\n--- Kurtarılan Olumsuz Örnekleri (İlk 5) ---")
    for ipucu, kyn, metin in celiski_bilgi["kurtarilan_ornekler"]:
        print(f"  [ipucu='{ipucu}' | {kyn}] {metin}...")

    print("\n--- Belirsiz Silinen Örnekler (İlk 3) ---")
    for et, kyn, metin in celiski_bilgi["silinen_ornekler"]:
        print(f"  [{et} | {kyn}] {metin}...")

    # Sayısal metin özellikleri ve aykırı değer temizliği
    df = sayisal_ozellik_ekle(df)
    q99_kelime = float(np.percentile(df["word_count"], 99))

    once_aykiri = len(df)
    df = df[(df["word_count"] >= 3) & (df["word_count"] <= q99_kelime)].copy()
    df = df[df["clean_text"].str.split().str.len() >= 2].copy()
    aykiri_silinen = once_aykiri - len(df)
    print(f"\n6. Aykırı uzunluk silinen (<3 veya >{q99_kelime:.0f} kelime): {aykiri_silinen}")

    df = df.reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"-> TEMİZ VERİ KAYDEDİLDİ                     : {OUT_CSV} ({len(df)} kayıt)")

    print("\n--- Güncel Sınıf Dağılımı ---")
    print(df["label"].value_counts().reindex(SINIF_SIRASI).to_string())

    print("\n--- Etiket Kaynağı Dağılımı ---")
    print(df["etiket_kaynagi"].value_counts().to_string())

    sayisal_cols = ["char_len", "word_count", "avg_word_len", "uppercase_count", "punct_count", "digit_count"]
    genel_ozet = df[sayisal_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(2)
    print("\n--- Genel Tanımlayıcı İstatistikler ---")
    print(genel_ozet.to_string())

    sinif_ozet = (
        df.groupby("label")["word_count"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reindex(SINIF_SIRASI)
        .round(2)
    )
    print("\n--- Sınıf Bazlı Kelime Uzunluğu İstatistikleri ---")
    print(sinif_ozet.to_string())

    guvenlik_dagilim = df["icerik_guvenlik"].value_counts().to_dict()
    print("\n--- İçerik Güvenliği Dağılımı (+18 / Aile) ---")
    print(guvenlik_dagilim)

    # 1) Sınıf Dağılımı
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
    counts = df["label"].value_counts().reindex(SINIF_SIRASI).fillna(0)
    bars = ax.bar(counts.index, counts.values, color=[RENK_PALETI[k] for k in counts.index], width=0.58)
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / len(df)
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(counts.values) * 0.015,
                f"{int(val)}\n(%{pct:.1f})", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Türkçe Haber Duygu Sınıflarının Dağılımı", fontsize=13, fontweight="bold")
    ax.set_xlabel("Duygu Sınıfı")
    ax.set_ylabel("Haber Sayısı")
    ax.set_ylim(0, max(counts.values) * 1.18)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_DIR, "01_sinif_dagilimi.png"), dpi=150)
    plt.close()

    # 2) Kelime Uzunluğu Histogram + KDE
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.histplot(df["word_count"], bins=35, kde=True, color="#2563eb", ax=ax)
    ort = df["word_count"].mean()
    med = df["word_count"].median()
    ax.axvline(ort, color="#dc2626", linestyle="--", linewidth=1.8, label=f"Ortalama: {ort:.1f}")
    ax.axvline(med, color="#16a34a", linestyle="-", linewidth=1.8, label=f"Medyan: {med:.1f}")
    ax.set_title("Haber Metni Kelime Uzunluğu Dağılımı (Temiz Veri)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Kelime Sayısı")
    ax.set_ylabel("Frekans")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_DIR, "02_kelime_uzunlugu_histogram.png"), dpi=150)
    plt.close()

    # 3) Sınıflara Göre Boxplot
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.boxplot(
        data=df, x="label", y="word_count", hue="label",
        order=SINIF_SIRASI, hue_order=SINIF_SIRASI,
        palette=RENK_PALETI, legend=False, ax=ax
    )
    ax.set_title("Duygu Sınıflarına Göre Kelime Uzunluğu Dağılımı (Boxplot)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Duygu Sınıfı")
    ax.set_ylabel("Kelime Sayısı")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_DIR, "03_sinif_uzunluk_boxplot.png"), dpi=150)
    plt.close()

    # 4) Kelime vs Karakter Scatter Plot
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ornek_df = df.sample(n=min(3000, len(df)), random_state=42)
    sns.scatterplot(
        data=ornek_df, x="word_count", y="char_len", hue="label",
        hue_order=SINIF_SIRASI, palette=RENK_PALETI, alpha=0.55, s=22, ax=ax
    )
    ax.set_title("Kelime Sayısı ve Karakter Uzunluğu İlişkisi (Scatter)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Kelime Sayısı")
    ax.set_ylabel("Karakter Uzunluğu")
    ax.legend(title="Duygu Sınıfı")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_DIR, "04_kelime_karakter_scatter.png"), dpi=150)
    plt.close()

    # 5) Korelasyon Heatmap
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    corr = df[sayisal_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, linewidths=0.5, ax=ax)
    ax.set_title("Metin Öznitelikleri Korelasyon Isı Haritası", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_DIR, "05_ozellik_korelasyon_heatmap.png"), dpi=150)
    plt.close()

    # 6) Sınıflara Göre En Ayırt Edici İlk 15 Türkçe Kelime (TF-IDF Ortalaması)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=3, sublinear_tf=True)
    X_tfidf = vec.fit_transform(df["clean_text"].astype(str).to_numpy(dtype=object))
    feature_names = np.array(vec.get_feature_names_out())

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), dpi=150)
    for ax, sinif in zip(axes, SINIF_SIRASI):
        mask = (df["label"] == sinif).to_numpy()
        mean_in = np.asarray(X_tfidf[mask].mean(axis=0)).ravel()
        mean_out = np.asarray(X_tfidf[~mask].mean(axis=0)).ravel()
        diff = mean_in - mean_out
        top_idx = diff.argsort()[-15:]
        ax.barh(feature_names[top_idx], diff[top_idx], color=RENK_PALETI[sinif], alpha=0.9)
        ax.set_title(f"{sinif} — Ayırt Edici Terimler", fontsize=12, fontweight="bold")
        ax.set_xlabel("Ortalama TF-IDF Farkı")
    fig.suptitle("Sınıflara Göre En Ayırt Edici İlk 15 Türkçe Kelime / İfade", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFIK_DIR, "06_sinif_ayirt_edici_kelimeler.png"), dpi=150)
    plt.close()

    # Özet JSON kaydı (Web paneli 2. sekmesi için)
    ozet = {
        "ham_kayit": int(ham_sayisi),
        "eksik_silinen": int(eksik_silinen + bos_temiz),
        "mukerrer_silinen": int(celiski_bilgi["mukerrer_silinen"]),
        "celiski_toplam_grup": int(celiski_bilgi["celiski_toplam_grup"]),
        "celiski_cogunluk_cozulen": int(celiski_bilgi["celiski_cogunluk_cozulen"]),
        "celiski_olumsuz_kurtarilan": int(celiski_bilgi["celiski_olumsuz_kurtarilan"]),
        "celiski_silinen": int(celiski_bilgi["celiski_silinen"]),
        "aykiri_silinen": int(aykiri_silinen),
        "temiz_kayit": int(len(df)),
        "q99_kelime_ust_sinir": round(q99_kelime, 1),
        "ortalama_kelime": round(float(df["word_count"].mean()), 2),
        "medyan_kelime": round(float(df["word_count"].median()), 2),
        "std_kelime": round(float(df["word_count"].std()), 2),
        "sinif_dagilimi": {k: int(v) for k, v in df["label"].value_counts().to_dict().items()},
        "etiket_kaynagi_dagilimi": {k: int(v) for k, v in df["etiket_kaynagi"].value_counts().to_dict().items()},
        "icerik_guvenlik_dagilimi": {k: int(v) for k, v in guvenlik_dagilim.items()},
        "kaynak_dagilimi": {k: int(v) for k, v in df["kaynak"].value_counts().to_dict().items()} if "kaynak" in df.columns else {},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)

    print("\n[OK] 6 Türkçe EDA grafiği güncellenerek 'grafikler/' klasörüne kaydedildi!")
    print(f"[OK] EDA özeti kaydedildi: {OUT_JSON}")


if __name__ == "__main__":
    main()