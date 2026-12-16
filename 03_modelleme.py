import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

# 1. VERİYİ YÜKLE VE TEMİZLE (Adım 1 ile tutarlı)
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, "haber_duygu_veriseti.csv")

df = pd.read_csv(csv_path, encoding="utf-8")
df = df.dropna(subset=["label", "text"]).copy()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""].drop_duplicates(subset=["label", "text"]).reset_index(drop=True)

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

# 2. EĞİTİM / TEST AYRIMI VE SIZINTISIZ TF-IDF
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

# 3. MODELLERİN TANIMLANMASI VE EĞİTİMİ (Naive Bayes, Karar Ağacı, KNN)
models = {
    "Naive Bayes (MultinomialNB)": MultinomialNB(),
    "Karar Agaci (DecisionTree)": DecisionTreeClassifier(random_state=42),
    "KNN (KNeighborsClassifier)": KNeighborsClassifier(n_neighbors=5, metric="cosine")
}

results = []

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")
    
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "F1_Macro": round(f1_macro, 4),
        "F1_Weighted": round(f1_weighted, 4)
    })
    
    print(f"\n==================== {name} ====================")
    print(classification_report(y_test, y_pred, digits=4))

results_df = pd.DataFrame(results).sort_values(by="F1_Weighted", ascending=False)
print("\n=== MODELLERİN KARŞILAŞTIRMA TABLOSU ===")
print(results_df.to_string(index=False))