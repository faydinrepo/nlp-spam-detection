"""
Notebook'larda ortak kullanılan fonksiyonlar.
- metin temizleme / normalizasyon
- kural tabanlı spam türü etiketleme
- veri yükleme
"""
import re
from pathlib import Path

import pandas as pd

ANA_DIZIN = Path(__file__).resolve().parent
HAM_VERI = ANA_DIZIN / "data" / "raw"
ISLENMIS_VERI = ANA_DIZIN / "data" / "processed"
SEKILLER = ANA_DIZIN / "figures"
SONUCLAR = ANA_DIZIN / "results"

SMS_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
ENRON_URL = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip"

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Veri yükleme
# ---------------------------------------------------------------------------
def _indir(url, hedef):
    import urllib.request
    hedef.parent.mkdir(parents=True, exist_ok=True)
    print(f"{hedef.name} bulunamadı, indiriliyor...")
    urllib.request.urlretrieve(url, hedef)


def sms_yukle():
    yol = HAM_VERI / "sms_spam.tsv"
    if not yol.exists():
        _indir(SMS_URL, yol)
    df = pd.read_csv(yol, sep="\t", header=None, names=["label", "text"], encoding="utf-8")
    df["kaynak"] = "sms"
    return df


def enron_yukle():
    yol = HAM_VERI / "enron_spam_data.zip"
    if not yol.exists():
        _indir(ENRON_URL, yol)
    df = pd.read_csv(yol, compression="zip")
    df = df.rename(columns={"Spam/Ham": "label"})
    # konu + gövde tek metin olarak kullanılıyor
    df["text"] = df["Subject"].fillna("") + " " + df["Message"].fillna("")
    df["kaynak"] = "enron"
    return df[["label", "text", "kaynak"]]


# ---------------------------------------------------------------------------
# Spam türleri (anahtar kelime kuralları)
# Sıra önemli: bir mesaj birden fazla kurala uyuyorsa ilk eşleşen tür atanır.
# ---------------------------------------------------------------------------
SPAM_TURLERI = {
    "odul_cekilis": r"\b(won|win|winner|prize|claim|awarded|award|draw|guaranteed|selected|bonus|cash|vouchers?|lucky|congrat\w*)\b",
    "arkadaslik_sohbet": r"\b(chat|date|dating|singles?|sexy|horny|xxx|flirt|girls?|lonely|meet|babe|naughty|sex|adult|dogging|laid)\b",
    "abonelik_icerik": r"\b(ringtones?|tones?|polyphonic|logos?|wallpapers?|subscription|subscribe|subscriber|club|poly|mp3|unsubscribe)\b",
    "kampanya_reklam": r"\b(offer|upgrade|camera|latest|nokia|motorola|sony|line rental|mins|discount|sale|free|delivery|orange|network|mobile|phone)\b",
}


def spam_turu_bul(metin):
    metin = metin.lower()
    for tur, desen in SPAM_TURLERI.items():
        if re.search(desen, metin):
            return tur
    return "diger"


# ---------------------------------------------------------------------------
# Temizleme
# ---------------------------------------------------------------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\S+\.(com|net|org|co\.uk|biz)\S*)")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
TEL_RE = re.compile(r"\b0?\d{5,}\b")          # uzun numaralar -> telefon / kısa kod
PARA_RE = re.compile(r"[£$€]\s?\d+([.,]\d+)?|\d+([.,]\d+)?\s?(p|pence|gbp|usd)\b")
SAYI_RE = re.compile(r"\d+")
NOKTALAMA_RE = re.compile(r"[^\w\s]")
BOSLUK_RE = re.compile(r"\s+")

KISALTMALAR = {
    r"\bu\b": "you",
    r"\bur\b": "your",
    r"\br\b": "are",
    r"\b2day\b": "today",
    r"\btxt\b": "text",
    r"\bmsg\b": "message",
    r"\bpls\b": "please",
    r"\bplz\b": "please",
}


def metin_temizle(metin, kisaltma_ac=True):
    """Küçük harf, URL/e-posta/telefon/para birimi için özel tokenlar,
    sayı ve noktalama temizliği."""
    metin = str(metin).lower()
    metin = metin.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    metin = metin.replace("#&gt;", "").replace("<#>", " ")

    metin = EMAIL_RE.sub(" emailtoken ", metin)
    metin = URL_RE.sub(" urltoken ", metin)
    metin = PARA_RE.sub(" paratoken ", metin)
    metin = TEL_RE.sub(" teltoken ", metin)
    metin = SAYI_RE.sub(" sayitoken ", metin)

    if kisaltma_ac:
        for desen, karsilik in KISALTMALAR.items():
            metin = re.sub(desen, karsilik, metin)

    metin = NOKTALAMA_RE.sub(" ", metin)
    metin = metin.replace("_", " ")
    return BOSLUK_RE.sub(" ", metin).strip()
