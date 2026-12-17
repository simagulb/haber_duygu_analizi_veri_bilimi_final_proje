import os
import re
import time
import requests
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_CSV = os.path.join(DATA_DIR, "turkce_haber_veriseti.csv")
os.makedirs(DATA_DIR, exist_ok=True)

HEADERS = {"User-Agent": "HaberDuyguAnaliziProjesi/1.0"}


def fetch_json(url: str, params: dict | None = None, retries: int = 4) -> dict:
    for attempt in range(retries):
        resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = 2.0 * (attempt + 1)
            print(f"  Sunucu yoğun ({resp.status_code}), {wait:.0f} sn bekleniyor...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
    raise RuntimeError(f"İstek başarısız oldu: {url}")


def get_class_names(dataset_id: str) -> list[str] | None:
    try:
        info = fetch_json(
            "https://datasets-server.huggingface.co/info",
            params={"dataset": dataset_id},
        )
        ds_info = info.get("dataset_info", {})
        candidates = [ds_info] + [v for v in ds_info.values() if isinstance(v, dict)]
        for cand in candidates:
            features = cand.get("features", {})
            if isinstance(features, dict):
                for col_name, meta in features.items():
                    if any(k in col_name.lower() for k in ("label", "sentiment", "duygu", "class")):
                        if isinstance(meta, dict) and "names" in meta:
                            return meta["names"]
    except Exception:
        pass
    return None


def map_label(raw_val, class_names: list[str] | None = None) -> str | None:
    if raw_val is None or (isinstance(raw_val, float) and pd.isna(raw_val)):
        return None

    if not isinstance(raw_val, bool):
        try:
            idx = int(raw_val)
            if str(raw_val).strip() == str(idx) and class_names and 0 <= idx < len(class_names):
                raw_val = class_names[idx]
        except (ValueError, TypeError):
            pass

    s = str(raw_val).strip().lower()
    if s in ("positive", "pozitif", "olumlu", "pos", "+1"):
        return "Olumlu"
    if s in ("negative", "negatif", "olumsuz", "neg", "-1"):
        return "Olumsuz"
    if s in ("neutral", "nötr", "notr", "neu"):
        return "Nötr"

    if "çok pozitif" in s or "pozitif" in s or "positive" in s or "olumlu" in s:
        return "Olumlu"
    if "çok negatif" in s or "negatif" in s or "negative" in s or "olumsuz" in s:
        return "Olumsuz"
    if "nötr" in s or "notr" in s or "neutral" in s:
        return "Nötr"

    m_num = re.search(r"([+-]?\d+)", s)
    if m_num:
        num = int(m_num.group(1))
        if num > 0:
            return "Olumlu"
        if num < 0:
            return "Olumsuz"
        return "Nötr"
    return None


def turkish_score(series: pd.Series) -> dict:
    samples = series.dropna().astype(str).str.strip()
    samples = samples[samples.str.len() > 5].head(200)
    if len(samples) == 0:
        return {"n": 0, "tr_char_rate": 0.0, "tr_hits": 0, "en_hits": 0, "score": -9999.0}

    tr_chars = set("çğıİöşüÇĞÖŞÜ")
    tr_words = {
        "ve", "ile", "bir", "bu", "için", "olarak", "şirket", "şirketin",
        "yüzde", "kâr", "arttı", "düştü", "zarar", "milyon", "milyar",
        "yıl", "göre", "satış", "gelir", "net", "olan", "oldu", "da", "de",
        "en", "pay", "karar", "tarihli", "yönetim", "kurulu", "açıklama"
    }
    en_words = {
        "the", "and", "of", "in", "to", "is", "for", "that", "with", "from",
        "on", "company", "will", "said", "by", "its", "as", "was", "are", "at"
    }

    has_tr_char = 0
    tr_hits = 0
    en_hits = 0
    for txt in samples:
        if any(ch in tr_chars for ch in txt):
            has_tr_char += 1
        norm = txt.replace("İ", "i").replace("I", "ı").lower().replace("\u0307", "")
        words = re.findall(r"[a-zçğıöşüâîû]+", norm)
        for w in words:
            if w in tr_words:
                tr_hits += 1
            if w in en_words:
                en_hits += 1

    tr_char_rate = has_tr_char / len(samples)
    score = (tr_hits - en_hits) + (tr_char_rate * 200.0)
    return {
        "n": len(samples),
        "tr_char_rate": round(tr_char_rate, 3),
        "tr_hits": tr_hits,
        "en_hits": en_hits,
        "score": round(score, 2),
    }


def download_parquet_df(dataset_id: str) -> tuple[pd.DataFrame, list[str] | None]:
    print(f"\n[İndiriliyor] {dataset_id} ...")
    class_names = get_class_names(dataset_id)
    pq_meta = fetch_json(
        "https://datasets-server.huggingface.co/parquet",
        params={"dataset": dataset_id},
    )
    pq_files = pq_meta.get("parquet_files", [])
    if not pq_files:
        raise RuntimeError(f"Parquet dosyası bulunamadı: {dataset_id}")

    dfs = []
    for idx, f_info in enumerate(pq_files):
        file_url = f_info["url"]
        tmp_path = os.path.join(DATA_DIR, f"_tmp_{idx}.parquet")
        try:
            resp = requests.get(file_url, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                f.write(resp.content)
            dfs.append(pd.read_parquet(tmp_path))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    full_df = pd.concat(dfs, ignore_index=True)
    print(f"  -> Toplam {len(full_df)} ham satır indirildi.")
    print(f"  -> Sütunlar: {list(full_df.columns)}")
    return full_df, class_names


def parse_aliemre(df: pd.DataFrame, class_names: list[str] | None) -> list[dict]:
    cols = list(df.columns)
    label_col = next(
        (c for c in cols if any(k in c.lower() for k in ("label", "sentiment", "duygu", "class"))),
        cols[-1],
    )
    candidate_cols = [
        c for c in cols
        if c != label_col and not any(k in c.lower() for k in ("label", "sentiment", "duygu", "class", "id"))
    ]

    print("\n  [Dil Kontrolü - aliemre2023 sütunları]")
    best_col = None
    best_stats = None
    for c in candidate_cols:
        series = df[c].dropna().astype(str).str.strip()
        if series.empty or series.str.len().mean() <= 5:
            continue
        stats = turkish_score(series)
        sample = series.iloc[0].replace("\n", " ")[:95]
        print(
            f"    * '{c}' | TR_harf_orani={stats['tr_char_rate']} | "
            f"TR={stats['tr_hits']} | EN={stats['en_hits']} | skor={stats['score']} | örnek: {sample}..."
        )
        if best_stats is None or stats["score"] > best_stats["score"]:
            best_col = c
            best_stats = stats

    if best_col is None or (best_stats["score"] <= 0 and best_stats["tr_char_rate"] < 0.15):
        print(
            "  [UYARI] aliemre2023 içinde Türkçe metin sütunu bulunamadı; "
            "İngilizce satırlar Türkçe veri setine EKLENMEDİ."
        )
        return []

    print(f"  [Seçilen Türkçe Sütun] '{best_col}' (skor={best_stats['score']})")
    parsed = []
    for _, r in df.iterrows():
        txt = str(r.get(best_col, "")).strip()
        lbl = map_label(r.get(label_col), class_names=class_names)
        if txt and lbl:
            parsed.append({"text": txt, "label": lbl, "kaynak": "aliemre_finans"})
    return parsed


def extract_kap_text(user_msg: str) -> str:
    s = str(user_msg).strip()
    for mk in ("Metin:", "Haber:", "Açıklama:", "Bildirim:", "İçerik:"):
        if mk in s:
            s = s.split(mk, 1)[1].strip()
    return re.sub(r"\s+", " ", s).strip()


def parse_kap(df: pd.DataFrame) -> list[dict]:
    cols = list(df.columns)
    parsed = []
    raw_preview = []

    if "messages" in cols:
        for _, r in df.iterrows():
            msgs = r.get("messages")
            if msgs is None:
                continue
            user_raw, asst_txt = "", ""
            for m in list(msgs):
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "")).lower()
                content = str(m.get("content", "")).strip()
                if role == "user":
                    user_raw = content
                elif role == "assistant":
                    asst_txt = content
            user_txt = extract_kap_text(user_raw)
            lbl = map_label(asst_txt)
            if user_txt and lbl:
                parsed.append({"text": user_txt, "label": lbl, "kaynak": "bist_kap"})
                if len(raw_preview) < 2:
                    raw_preview.append((lbl, asst_txt[:60], user_txt[:150]))
    else:
        text_col = next((c for c in cols if any(k in c.lower() for k in ("text", "haber", "metin", "content", "input", "instruction"))), cols[0])
        label_col = next((c for c in cols if any(k in c.lower() for k in ("label", "sentiment", "score", "output", "duygu"))), cols[-1])
        for _, r in df.iterrows():
            txt = extract_kap_text(r.get(text_col, ""))
            raw_lbl = str(r.get(label_col, "")).strip()
            lbl = map_label(raw_lbl)
            if txt and lbl:
                parsed.append({"text": txt, "label": lbl, "kaynak": "bist_kap"})
                if len(raw_preview) < 2:
                    raw_preview.append((lbl, raw_lbl[:60], txt[:150]))

    if parsed:
        stats = turkish_score(pd.Series([x["text"] for x in parsed]))
        print(
            f"\n  [Dil Kontrolü - bist_kap] TR_harf_orani={stats['tr_char_rate']} | "
            f"TR={stats['tr_hits']} | EN={stats['en_hits']} | skor={stats['score']}"
        )
        for lbl, raw_lbl, txt in raw_preview:
            print(f"    * [{lbl} | ham='{raw_lbl}'] {txt}...")

    return parsed


def main():
    all_records = []

    df1, names1 = download_parquet_df("aliemre2023/turkish-financial-sentiment-dataset")
    rec1 = parse_aliemre(df1, names1)
    print(f"  [OK] aliemre2023 eklenen Türkçe kayıt: {len(rec1)}")
    all_records.extend(rec1)

    try:
        df2, _ = download_parquet_df("finansai/kap-turkish-financial-sentiment")
        rec2 = parse_kap(df2)
        print(f"  [OK] bist_kap eklenen kayıt: {len(rec2)}")
        all_records.extend(rec2)
    except Exception as e:
        print(f"  [Uyarı] KAP veri seti indirilemedi: {e}")

    if not all_records:
        print("\n[HATA] Hiç Türkçe kayıt alınamadı. Terminal çıktısını paylaşın, alternatif kaynağa geçelim.")
        return

    df = pd.DataFrame(all_records)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip().str.len() > 0].reset_index(drop=True)

    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("\n================ ADIM 1 ÖZET ================")
    print(f"Kaydedilen dosya : {OUT_CSV}")
    print(f"Toplam ham kayıt : {len(df)}")
    print("\nKaynak dağılımı:")
    print(df["kaynak"].value_counts().to_string())
    print("\nSınıf dağılımı:")
    print(df["label"].value_counts().to_string())
    print("\nHer kaynak ve sınıftan örnek 1 kayıt:")
    for src_name in df["kaynak"].unique():
        print(f"\n  --- {src_name} ---")
        for lbl in ("Olumlu", "Nötr", "Olumsuz"):
            sub = df[(df["kaynak"] == src_name) & (df["label"] == lbl)]
            if not sub.empty:
                print(f"  [{lbl}] {sub.iloc[0]['text'][:130]}...")


if __name__ == "__main__":
    main()