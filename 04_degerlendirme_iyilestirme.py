import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score
)

# 1. VERİYİ YÜKLE VE TEMİZLE
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, "haber_duygu_veriseti.csv")
grafik_dir = os.path.join(base_dir, "grafikler")
os.makedirs(grafik_dir, exist_ok=True)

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

# 2. EĞİTİM / TEST AYRIMI
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

labels_order = ["negative", "neutral", "positive"]

base_models = {
    "Naive_Bayes": MultinomialNB(),
    "Karar_Agaci": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine")
}

# 3. CONFUSION MATRIX VE 5-KATLI CROSS-VALIDATION (PIPELINE İLE SIZINTISIZ)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("=== 5-KATLI CROSS-VALIDATION SONUÇLARI (EĞİTİM SETİ ÜZERİNDE) ===")
for name, clf in base_models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2))),
        ("model", clf)
    ])
    
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_weighted")
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    
    print(f"\n[{name}]")
    print(f"CV Accuracy : {cv_acc.mean():.4f} (+/- {cv_acc.std():.4f})")
    print(f"CV F1_Weight: {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")
    print(f"Test Acc    : {accuracy_score(y_test, y_pred):.4f} | Test F1_Weight: {f1_score(y_test, y_pred, average='weighted'):.4f}")
    
    # Confusion Matrix görseli kaydet
    plt.figure(figsize=(6, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels_order,
        yticklabels=labels_order
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")
    plt.tight_layout()
    plt.savefig(os.path.join(grafik_dir, f"cm_{name.lower()}.png"), dpi=150)
    plt.close()

# 4. HİPERPARAMETRE OPTİMİZASYONU (GridSearchCV)
# En yüksek genel performans veren Naive Bayes ve daha dengeli Karar Ağacı için arama yapalım
print("\n=== HİPERPARAMETRE OPTİMİZASYONU (GRIDSEARCHCV) ===")

nb_pipe = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("model", MultinomialNB())
])

nb_param_grid = {
    "tfidf__max_features": [2000, 3000, 5000],
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "model__alpha": [0.1, 0.5, 1.0, 2.0]
}

nb_grid = GridSearchCV(
    nb_pipe,
    param_grid=nb_param_grid,
    cv=cv,
    scoring="f1_weighted",
    n_jobs=-1
)
nb_grid.fit(X_train, y_train)

best_nb_pred = nb_grid.predict(X_test)
print("\nEn İyi Naive Bayes Parametreleri:", nb_grid.best_params_)
print(f"En İyi Naive Bayes CV F1_Weighted: {nb_grid.best_score_:.4f}")
print(f"Optimize Naive Bayes Test Acc    : {accuracy_score(y_test, best_nb_pred):.4f}")
print(f"Optimize Naive Bayes Test F1_W   : {f1_score(y_test, best_nb_pred, average='weighted'):.4f}")
print("\nOptimize Naive Bayes Sınıflandırma Raporu:")
print(classification_report(y_test, best_nb_pred, digits=4))

# Karar Ağacı için de aşırı öğrenmeyi (overfitting) sınırlamak adına GridSearchCV
dt_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2))),
    ("model", DecisionTreeClassifier(random_state=42))
])

dt_param_grid = {
    "model__max_depth": [10, 20, 35, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4]
}

dt_grid = GridSearchCV(
    dt_pipe,
    param_grid=dt_param_grid,
    cv=cv,
    scoring="f1_weighted",
    n_jobs=-1
)
dt_grid.fit(X_train, y_train)

best_dt_pred = dt_grid.predict(X_test)
print("\nEn İyi Karar Ağacı Parametreleri:", dt_grid.best_params_)
print(f"En İyi Karar Ağacı CV F1_Weighted: {dt_grid.best_score_:.4f}")
print(f"Optimize Karar Ağacı Test Acc    : {accuracy_score(y_test, best_dt_pred):.4f}")
print(f"Optimize Karar Ağacı Test F1_W   : {f1_score(y_test, best_dt_pred, average='weighted'):.4f}")

# En iyi modeli belirle ve kaydet
if f1_score(y_test, best_nb_pred, average="weighted") >= f1_score(y_test, best_dt_pred, average="weighted"):
    en_iyi_model = nb_grid.best_estimator_
    en_iyi_ad = "Optimize Naive Bayes"
else:
    en_iyi_model = dt_grid.best_estimator_
    en_iyi_ad = "Optimize Karar Agaci"

import joblib
model_path = os.path.join(base_dir, "en_iyi_duygu_modeli.joblib")
joblib.dump(en_iyi_model, model_path)
print(f"\nEn iyi model ({en_iyi_ad}) '{model_path}' dosyasına kaydedildi!")