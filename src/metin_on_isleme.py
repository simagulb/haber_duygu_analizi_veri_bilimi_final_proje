import re
import unicodedata

# Duygu kutbunu ve şiddetini taşıyan kelimeler bu listeden özellikle ÇIKARILMIŞTIR:
# (hiç, ama, az, çok, daha, en, değil, yok, olmadı, olmaz)
TURKISH_STOPWORDS = {
    "acaba", "aslında", "bazı", "belki", "biri", "birkaç", "birşey", "biz",
    "bu", "da", "de", "defa", "diye", "eğer", "gibi", "hem", "hepsi", "her",
    "için", "ile", "ise", "kez", "ki", "kim", "mı", "mi", "mu", "mü", "nasıl",
    "ne", "neden", "nerde", "nerede", "nereye", "niçin", "niye", "o", "sanki",
    "şey", "siz", "şu", "tüm", "ve", "veya", "ya", "yani", "bir", "olan",
    "olarak", "oldu", "olduğu", "tarafından", "üzere", "göre", "kadar",
    "sonra", "önce", "karşı", "ilgili", "ilişkin", "ait", "hakkında",
}

# Korunması gereken kritik duygu/olumsuzluk kelimeleri (birim testlerde doğrulanır)
KORUNAN_DUYGU_KELIMELERI = {"hiç", "ama", "az", "çok", "daha", "en", "değil", "yok"}

# Hocanın derste belirttiği içerik güvenliği katmanı (+18 / Hassas vs. Aile / Genel)
HASSAS_ICERIK_KALIP_LISTESI = [
    r"\bsilah\w*", r"\bçatışma\w*", r"\bsaldırı\w*", r"\bcinayet\w*",
    r"\böldür\w*", r"\bölüm\w*", r"\bşiddet\w*", r"\bterör\w*",
    r"\bbomba\w*", r"\byaralan\w*", r"\bgasp\w*", r"\bbıçak\w*",
    r"\bvuruldu\w*", r"\bkanlı\w*", r"\bsuç\w*", r"\buşturucu\w*",
    r"\buyuşturucu\w*", r"\bişkence\w*", r"\btaciz\w*", r"\bistismar\w*",
    r"\bintihar\w*", r"\bkaza\w*\s+sonucu\s+öl\w*", r"\bölü\s+bulun\w*",
]
_HASSAS_REGEX = re.compile("|".join(HASSAS_ICERIK_KALIP_LISTESI), flags=re.IGNORECASE)

# Türkçe karakterleri eksiksiz koruyan regex kalıpları
_URL_REGEX = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_KAP_BASLIK_REGEX = re.compile(r"\b(KONU|ÖZET|METİN)\s*:\s*", flags=re.IGNORECASE)
_NON_TR_LETTERS_REGEX = re.compile(r"[^a-zçğıöşüâîû\s]")
_MULTI_SPACE_REGEX = re.compile(r"\s+")


def turkish_lower(text: str) -> str:
    """Türkçe Unicode kurallarına göre (İ->i, I->ı) güvenli küçük harf dönüşümü."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = s.replace("İ", "i").replace("I", "ı").lower()
    # Python/veri kaynaklı görünmez birleştirici nokta (U+0307) kalıntısını sil
    s = s.replace("\u0307", "")
    return s


def clean_turkish_text(text: str, remove_stopwords: bool = True) -> str:
    """Türkçe harfleri kaybetmeden metni modelleme için temizler."""
    if text is None:
        return ""
    s = _KAP_BASLIK_REGEX.sub(" ", str(text))
    s = _URL_REGEX.sub(" ", s)
    s = turkish_lower(s)
    # Kesme işaretli ekleri boşluk yerine bitişik veya boşlukla temizle (örn: "şirket'in" -> "şirketin")
    s = s.replace("'", "").replace("’", "")
    s = _NON_TR_LETTERS_REGEX.sub(" ", s)
    s = _MULTI_SPACE_REGEX.sub(" ", s).strip()

    if not remove_stopwords:
        return s

    tokens = [
        tok for tok in s.split()
        if len(tok) >= 2 and (tok not in TURKISH_STOPWORDS or tok in KORUNAN_DUYGU_KELIMELERI)
    ]
    return " ".join(tokens)


def icerik_guvenlik_siniflandir(text: str) -> dict:
    """
    Haberi 'Hassas İçerik (+18)' veya 'Genel / Aile İçeriği' olarak etiketler.
    """
    norm = turkish_lower(text)
    bulunan = sorted(set(m.group(0).strip() for m in _HASSAS_REGEX.finditer(norm)))
    if bulunan:
        return {
            "etiket": "Hassas İçerik (+18)",
            "aileye_uygun": False,
            "kod": "hassas",
            "tetikleyiciler": bulunan[:5],
        }
    return {
        "etiket": "Genel / Aile İçeriği",
        "aileye_uygun": True,
        "kod": "aile",
        "tetikleyiciler": [],
    }


def _birim_testleri_calistir():
    print("========== ADIM 2 BİRİM TESTLERİ ==========")

    # Test 1: Türkçe büyük/küçük harf (İ->i, I->ı ve U+0307 yok)
    girdi1 = "ŞİRKETİN KÂRI ARTTI, IŞIK YILINDA İHRACAT BÜYÜDÜ"
    sonuc1 = turkish_lower(girdi1)
    assert "\u0307" not in sonuc1, "U+0307 kalıntısı bulundu!"
    assert "i" in sonuc1 and "ı" in sonuc1, "İ/I dönüşümü hatalı!"
    print(f"[OK] Test 1 (Unicode): {sonuc1}")

    # Test 2: Harf kaybı olmaması
    girdi2 = "Fabrikada üretim durdu ve onlarca çalışanın işine son verildi."
    sonuc2 = clean_turkish_text(girdi2)
    for beklenen in ("üretim", "çalışanın", "işine"):
        assert beklenen in sonuc2, f"Harf kaybı: '{beklenen}' bulunamadı -> {sonuc2}"
    print(f"[OK] Test 2 (Harf Koruma): {sonuc2}")

    # Test 3: Kritik duygu kelimelerinin korunması
    girdi3 = "Satışlarda hiç artış değil, aksine çok sert düşüş yaşandı ama umut yok."
    sonuc3 = clean_turkish_text(girdi3)
    for kelime in ("hiç", "değil", "çok", "ama", "yok"):
        assert kelime in sonuc3, f"Duygu kelimesi silinmiş: '{kelime}' -> {sonuc3}"
    print(f"[OK] Test 3 (Duygu Kelimeleri): {sonuc3}")

    # Test 4: Hassas / +18 vs Aile İçeriği
    girdi4a = "Gece saatlerinde çıkan silahlı saldırı ve çatışmada iki kişi yaralandı."
    girdi4b = "Şirket 2026 yılı ilk çeyreğinde net kârını yüzde 20 artırdı."
    res4a = icerik_guvenlik_siniflandir(girdi4a)
    res4b = icerik_guvenlik_siniflandir(girdi4b)
    assert res4a["kod"] == "hassas" and res4b["kod"] == "aile"
    print(f"[OK] Test 4a (Hassas): {res4a['etiket']} -> {res4a['tetikleyiciler']}")
    print(f"[OK] Test 4b (Aile)  : {res4b['etiket']}")

    print("\nTÜM BİRİM TESTLERİ BAŞARIYLA GEÇTİ!")


if __name__ == "__main__":
    _birim_testleri_calistir()