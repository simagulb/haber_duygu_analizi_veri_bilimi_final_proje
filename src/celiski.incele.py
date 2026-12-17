import os
import re
import pandas as pd

from metin_on_isleme import clean_turkish_text, turkish_lower

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_CSV = os.path.join(BASE_DIR, "data", "turkce_haber_veriseti.csv")


def clean_keep_digits(text: str) -> str:
    s = re.sub(r"\b(KONU|ÖZET|METİN)\s*:\s*", " ", str(text), flags=re.IGNORECASE)
    s = re.sub(r"https?://\S+|www\.\S+", " ", s, flags=re.IGNORECASE)
    s = turkish_lower(s)
    s = s.replace("'", "").replace("’", "")
    s = re.sub(r"[^a-zçğıöşüâîû0-9%\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    df = pd.read_csv(IN_CSV, encoding="utf-8-sig").dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0].copy()

    df["clean_text"] = df["text"].apply(clean_turkish_text)
    df["clean_digits"] = df["text"].apply(clean_keep_digits)

    print("========== ÇELİŞKİLİ KAYIT TEŞHİS RAPORU ==========")
    print(f"Ham satır sayısı                  : {len(df)}")
    print(f"Boş kalan clean_text sayısı       : {(df['clean_text'] == '').sum()}")

    # 1) Mevcut clean_text üzerinden çelişki
    dedup = df.drop_duplicates(subset=["clean_text", "label"]).copy()
    lbl_nunique = dedup.groupby("clean_text")["label"].nunique()
    conflict_keys = lbl_nunique[lbl_nunique > 1].index
    conflict_df = dedup[dedup["clean_text"].isin(conflict_keys)].copy()

    print(f"\n[Mevcut clean_text] Çelişkili grup sayısı : {len(conflict_keys)}")
    print(f"[Mevcut clean_text] Silinen toplam satır  : {len(conflict_df)}")
    print("\nSilinenlerin sınıf dağılımı:")
    print(conflict_df["label"].value_counts().to_string())
    print("\nSilinenlerin kaynak dağılımı:")
    print(conflict_df["kaynak"].value_counts().to_string())

    # 2) Ham metinde zaten çelişki var mı?
    dedup_raw = df.drop_duplicates(subset=["text", "label"]).copy()
    raw_n = dedup_raw.groupby("text")["label"].nunique()
    raw_conflict_rows = dedup_raw[dedup_raw["text"].isin(raw_n[raw_n > 1].index)]
    print(f"\n[Ham text] Doğrudan kaynakta çelişen satır  : {len(raw_conflict_rows)}")

    # 3) Rakamlar ve % işareti korunursa ne oluyor?
    dedup_dig = df.drop_duplicates(subset=["clean_digits", "label"]).copy()
    dig_n = dedup_dig.groupby("clean_digits")["label"].nunique()
    dig_conflict_rows = dedup_dig[dedup_dig["clean_digits"].isin(dig_n[dig_n > 1].index)]
    print(f"[Rakam+% korununca] Çelişen satır sayısı    : {len(dig_conflict_rows)}")

    # 4) Hangi kaynak çiftleri çakışıyor?
    grp_sources = conflict_df.groupby("clean_text")["kaynak"].nunique()
    print(f"\nSadece tek kaynak içi çelişen grup          : {(grp_sources == 1).sum()}")
    print(f"İki kaynak arası (aliemre x kap) çelişen    : {(grp_sources > 1).sum()}")

    # 5) En büyük 5 çelişkili grup örneği
    print("\n--- En Büyük 5 Çelişkili Grup ---")
    top_groups = conflict_df["clean_text"].value_counts().head(5).index
    for i, key in enumerate(top_groups, start=1):
        sub = conflict_df[conflict_df["clean_text"] == key]
        print(f"\n[{i}] clean_text ({len(sub)} satır): '{key[:110]}'")
        for _, row in sub.iterrows():
            print(f"    - [{row['label']} | {row['kaynak']}] {row['text'][:120]}...")


if __name__ == "__main__":
    main()