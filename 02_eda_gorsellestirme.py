import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

sns.set_theme(style="whitegrid")

# 1. VERİYİ YÜKLE VE ÖZELLİKLERİ HAZIRLA
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, "haber_duygu_veriseti.csv")
grafik_dir = os.path.join(base_dir, "grafikler")
os.makedirs(grafik_dir, exist_ok=True)

df = pd.read_csv(csv_path, encoding="utf-8")
df = df.dropna(subset=["label", "text"]).copy()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""].drop_duplicates(subset=["label", "text"]).reset_index(drop=True)

df["char_len"] = df["text"].str.len()
df["word_count"] = df["text"].str.split().str.len()
df["uppercase_count"] = df["text"].apply(lambda s: sum(1 for c in s if c.isupper()))
df["punct_count"] = df["text"].apply(lambda s: sum(1 for c in s if not c.isalnum() and not c.isspace()))

stop_words = set(ENGLISH_STOP_WORDS)

def clean_news_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [w for w in text.split() if len(w) > 1 and w not in stop_words]
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(clean_news_text)
df = df[df["clean_text"].str.strip() != ""].reset_index(drop=True)

# 2. TEMEL İSTATİSTİKLER
print("=== SINIF DAĞILIMI ===")
print(df["label"].value_counts())
print("\n=== SAYISAL ÖZELLİK İSTATİSTİKLERİ (GENEL) ===")
print(df[["char_len", "word_count", "uppercase_count", "punct_count"]].agg(["mean", "median", "std"]).round(2))

print("\n=== SINIF BAZINDA KELİME VE KARAKTER UZUNLUĞU ===")
print(df.groupby("label")[["char_len", "word_count"]].agg(["count", "mean", "median", "std"]).round(2))

# 3. GRAFİK 1: HABER KELİME SAYISI HİSTOGRAMI
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="word_count", bins=30, kde=True, color="#4C72B0")
plt.title("Haber Metinlerinin Kelime Sayısı Dağılımı (Histogram)")
plt.xlabel("Kelime Sayısı")
plt.ylabel("Haber Frekansı")
plt.tight_layout()
plt.savefig(os.path.join(grafik_dir, "01_kelime_sayisi_histogram.png"), dpi=150)
plt.close()

# 4. GRAFİK 2: DUYGU SINIFLARINA GÖRE KELİME SAYISI BOXPLOT
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="label", y="word_count", palette="Set2")
plt.title("Duygu Sınıflarına Göre Kelime Sayısı Dağılımı (Boxplot)")
plt.xlabel("Duygu Sınıfı")
plt.ylabel("Kelime Sayısı")
plt.tight_layout()
plt.savefig(os.path.join(grafik_dir, "02_sinif_kelime_boxplot.png"), dpi=150)
plt.close()

# 5. GRAFİK 3: KARAKTER UZUNLUĞU vs. KELİME SAYISI SCATTER
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="word_count", y="char_len", hue="label", alpha=0.55)
plt.title("Kelime Sayısı ile Karakter Uzunluğu İlişkisi (Scatter)")
plt.xlabel("Kelime Sayısı")
plt.ylabel("Karakter Uzunluğu")
plt.tight_layout()
plt.savefig(os.path.join(grafik_dir, "03_kelime_karakter_scatter.png"), dpi=150)
plt.close()

# 6. GRAFİK 4: SAYISAL ÖZELLİKLER KORELASYON ISI HARİTASI (HEATMAP)
corr_cols = ["char_len", "word_count", "uppercase_count", "punct_count"]
corr_matrix = df[corr_cols].corr()

plt.figure(figsize=(7, 5))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", square=True)
plt.title("Sayısal Metin Özellikleri Korelasyon Matrisi (Heatmap)")
plt.tight_layout()
plt.savefig(os.path.join(grafik_dir, "04_korelasyon_heatmap.png"), dpi=150)
plt.close()

# 7. GRAFİK 5: SINIFLARA GÖRE EN SIK GEÇEN İLK 10 KELİME
siniflar = ["positive", "neutral", "negative"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=False)

for ax, sinif in zip(axes, siniflar):
    kelimeler = []
    for satir in df[df["label"] == sinif]["clean_text"]:
        kelimeler.extend(satir.split())
    en_sik = Counter(kelimeler).most_common(10)
    if en_sik:
        kelime_list, adet_list = zip(*reversed(en_sik))
        ax.barh(kelime_list, adet_list, color="#55A868" if sinif == "positive" else ("#C44E52" if sinif == "negative" else "#8172B3"))
    ax.set_title(f"{sinif.capitalize()} - En Sık 10 Kelime")
    ax.set_xlabel("Frekans")

plt.tight_layout()
plt.savefig(os.path.join(grafik_dir, "05_sinif_en_sik_kelimeler.png"), dpi=150)
plt.close()

print("\nTüm EDA grafikleri 'grafikler/' klasörüne kaydedildi!")