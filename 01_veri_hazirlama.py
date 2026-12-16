import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

# 1. VERİ YÜKLEME VE TEMİZLİK GEREKÇELERİ
# Gerekçe 1: 'label' veya 'text' sütunlarında eksik değer varsa eğitim bozulur; bu kayıtlar temizlenir.
# Gerekçe 2: Aynı haber metni ve duygu etiketi tekrar ediyorsa eğitim/test ayrımında
# ezberleme (overfitting) riski oluşturur; mükerrer kayıtlar çıkarılır.
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, "haber_duygu_veriseti.csv")

df = pd.read_csv(csv_path, encoding="utf-8")

baslangic_satir = len(df)
df = df.dropna(subset=["label", "text"]).copy()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""].drop_duplicates(subset=["label", "text"]).reset_index(drop=True)

# Gerekçe 3: Keşifsel veri analizinde (EDA) haber uzunluklarını ve sınıf bazlı
# farklılıkları inceleyebilmek için temel sayısal özellikler üretilir.
df["char_len"] = df["text"].str.len()
df["word_count"] = df["text"].str.split().str.len()
df["uppercase_count"] = df["text"].apply(lambda s: sum(1 for c in s if c.isupper()))
df["punct_count"] = df["text"].apply(lambda s: sum(1 for c in s if not c.isalnum() and not c.isspace()))

# 2. METİN NORMALİZASYONU
# Gerekçe 4: Metin sınıflandırmada noktalama işaretleri, sayılar ve sık geçen
# etkisiz kelimeler (stop words) gürültüyü azaltıp duygu taşıyan kelimelere odaklanmak için ayıklanır.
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

print(f"Başlangıç satır: {baslangic_satir} -> Temiz satır: {len(df)}")
print("\nSınıf dağılımı:")
print(df["label"].value_counts())

# 3. SIZINTISIZ EĞİTİM/TEST AYRIMI VE TF-IDF DÖNÜŞÜMÜ
# Gerekçe 5: Veri sızıntısını (data leakage) önlemek için eğitim/test ayrımı önce yapılır;
# TF-IDF yalnızca X_train üzerinde fit edilir, X_test için yalnızca transform uygulanır.
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df["clean_text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

print("\nX_train TF-IDF boyutu:", X_train_tfidf.shape)
print("X_test TF-IDF boyutu :", X_test_tfidf.shape)