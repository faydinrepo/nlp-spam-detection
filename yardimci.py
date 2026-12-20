"""
Notebook'larda ve demo uygulamasında ortak kullanılan fonksiyonlar.

- veri yükleme (SMS Spam Collection, Enron-Spam, opsiyonel: Türkçe SMS, SMS phishing)
- metin temizleme / normalizasyon (İngilizce ve Türkçe)
- kural tabanlı spam türü etiketleme
- geleneksel model kurulumu
- değerlendirme metrikleri, bootstrap güven aralığı, McNemar testi
"""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ANA_DIZIN = Path(__file__).resolve().parent
HAM_VERI = ANA_DIZIN / "data" / "raw"
ISLENMIS_VERI = ANA_DIZIN / "data" / "processed"
SEKILLER = ANA_DIZIN / "figures"
SONUCLAR = ANA_DIZIN / "results"
TAHMINLER = SONUCLAR / "tahminler"
MODELLER = ANA_DIZIN / "models"

SMS_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
ENRON_URL = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip"

# Opsiyonel veri setleri (README'ye bakınız)
TURKCE_SMS_DOSYASI = HAM_VERI / "TurkishSMSCollection.csv"
# Turkish SMS Collection'ın Hugging Face'teki herkese açık kopyası (asıl kaynak: Kaggle, Karasoy & Ballı 2021)
TURKCE_SMS_URL = "https://huggingface.co/spaces/NimaKL/spamd/resolve/main/TurkishSMSCollection.csv"
SMISHING_DOSYASI = HAM_VERI / "Dataset_5971.csv"

RANDOM_STATE = 42


def klasorleri_olustur():
    for k in (HAM_VERI, ISLENMIS_VERI, SEKILLER, SONUCLAR, TAHMINLER, MODELLER):
        k.mkdir(parents=True, exist_ok=True)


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


def _esnek_csv_oku(yol):
    """Ayracı (',' ';' '\\t') ve kodlamayı otomatik deneyerek CSV okur."""
    son_hata = None
    for kodlama in ("utf-8", "utf-8-sig", "cp1254", "latin-1"):
        for ayrac in (None, ";", ",", "\t"):
            try:
                df = pd.read_csv(yol, sep=ayrac, engine="python", encoding=kodlama)
                if df.shape[1] >= 2:
                    return df
            except Exception as e:  # noqa: BLE001
                son_hata = e
    raise ValueError(f"{yol.name} okunamadı: {son_hata}")


def turkce_sms_indir():
    """Türkçe veri yoksa indirmeyi dener. Başarılıysa True döner."""
    if TURKCE_SMS_DOSYASI.exists():
        return True
    try:
        _indir(TURKCE_SMS_URL, TURKCE_SMS_DOSYASI)
        return TURKCE_SMS_DOSYASI.stat().st_size > 10_000
    except Exception as e:  # noqa: BLE001
        print(f"Türkçe veri indirilemedi ({e}). README'deki adımla elle indirebilirsiniz.")
        if TURKCE_SMS_DOSYASI.exists():
            TURKCE_SMS_DOSYASI.unlink()
        return False


def turkce_sms_yukle():
    """Turkish SMS Collection (Karasoy & Ballı, 2021).

    Kaggle'daki dosya `Message` (metin) ve `Group` (1 = spam, 2 = normal) sütunlarını
    içerir; sütun adları farklıysa metin ve etiket sütunu otomatik bulunur.
    Dosya yoksa None döner.
    """
    if not TURKCE_SMS_DOSYASI.exists():
        return None
    df = _esnek_csv_oku(TURKCE_SMS_DOSYASI)
    kolonlar = {c.lower().strip(): c for c in df.columns}

    metin_kol = next((kolonlar[k] for k in ("message", "mesaj", "text", "sms") if k in kolonlar), None)
    if metin_kol is None:  # en uzun ortalama metne sahip sütun
        metin_kol = max(df.columns, key=lambda c: df[c].astype(str).str.len().mean())

    etiket = None
    if "group" in kolonlar:
        g = df[kolonlar["group"]]
        etiket = np.where(g.astype(str).str.strip().isin(["1", "spam"]), "spam", "ham")
    else:
        for k in ("grouptext", "label", "etiket", "class", "sinif"):
            if k in kolonlar:
                v = df[kolonlar[k]].astype(str).str.lower().str.strip()
                etiket = np.where(v.isin(["spam", "1"]), "spam", "ham")
                break
    if etiket is None:
        raise ValueError("Türkçe SMS dosyasında etiket sütunu bulunamadı (Group / label).")

    sonuc = pd.DataFrame({"label": etiket, "text": df[metin_kol].astype(str).str.strip()})
    sonuc = sonuc[sonuc["text"].str.len() > 0]
    sonuc["kaynak"] = "turkce_sms"
    return sonuc.reset_index(drop=True)


def smishing_yukle():
    """SMS Phishing Dataset (Mishra & Soni, 2022, Mendeley Data). Dosya yoksa None döner.

    Sütunlar: LABEL (ham / spam / smishing), TEXT, URL, EMAIL, PHONE.
    """
    if not SMISHING_DOSYASI.exists():
        return None
    df = _esnek_csv_oku(SMISHING_DOSYASI)
    kolonlar = {c.lower().strip(): c for c in df.columns}
    sonuc = pd.DataFrame({
        "label": df[kolonlar["label"]].astype(str).str.lower().str.strip(),
        "text": df[kolonlar["text"]].astype(str).str.strip(),
    })
    sonuc["kaynak"] = "smishing"
    return sonuc


def normal_anahtar(metin):
    """Tekrar/sızıntı kontrolü için kaba anahtar: yalnız harf ve rakamlar, küçük harf."""
    return re.sub(r"[^0-9a-z]", "", str(metin).lower())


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
GORULMEYEN_TURLER = list(SPAM_TURLERI)

# Demo için Türkçe karşılıklar (yalnızca görüntüleme amaçlı, deneylerde kullanılmaz)
SPAM_TURLERI_TR = {
    "odul_cekilis": r"(kazand|ödül|odul|hediye|çekiliş|cekilis|tebrik|bonus|şanslı|sansli)",
    "arkadaslik_sohbet": r"(sohbet|bekar|yalnız|yalniz|tanış|tanis|flört|flort|arkadaş ara)",
    "abonelik_icerik": r"(abone|üyelik|uyelik|zil sesi|melodi|haftalık paket|haftalik paket)",
    "kampanya_reklam": r"(indirim|kampanya|fırsat|firsat|kredi|faiz|ücretsiz|ucretsiz|bahis|sipariş|siparis)",
}


def spam_turu_bul(metin, dil="en"):
    kurallar = SPAM_TURLERI_TR if dil == "tr" else SPAM_TURLERI
    metin = kucuk_harf(metin, dil)
    for tur, desen in kurallar.items():
        if re.search(desen, metin):
            return tur
    return "diger"


def eslesen_turler(metin):
    """Mesajın uyduğu tüm kuralları döndürür (kural belirsizliğini ölçmek için)."""
    metin = kucuk_harf(metin)
    return [tur for tur, desen in SPAM_TURLERI.items() if re.search(desen, metin)]


# ---------------------------------------------------------------------------
# Temizleme
# ---------------------------------------------------------------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\S+\.(com|net|org|co\.uk|biz|info|ly|tr|io)(/\S*)?\b)")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
# Boşluklu Türk numarası biçimleri: 0532 111 22 33, +90 532 111 22 33, 0850 123 45 67
TR_TEL_RE = re.compile(r"(\+?90[\s-]?)?\(?0?\d{3}\)?[\s-]\d{3}[\s-]\d{2}[\s-]\d{2}\b")
TEL_RE = re.compile(r"\b0?\d{5,}\b")          # uzun numaralar -> telefon / kısa kod
PARA_RE = re.compile(
    r"[£$€₺]\s?\d+([.,]\d+)*"
    r"|\d+([.,]\d+)*\s?(p|pence|gbp|usd|eur|euro|tl|try|lira)\b"
)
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

OZEL_TOKENLAR = ["emailtoken", "urltoken", "paratoken", "teltoken", "sayitoken"]


def kucuk_harf(metin, dil="en"):
    """Unicode güvenli küçük harf.

    Python'un str.lower() fonksiyonu 'İ' harfini 'i' + birleşik nokta (U+0307) yapar;
    bu nokta sonra noktalama temizliğinde boşluğa dönüşüp kelimeleri böler
    ('İNDİRİM' -> 'i ndi ri m'). Türkçede ayrıca 'I' -> 'ı' olmalıdır.
    """
    metin = unicodedata.normalize("NFC", str(metin))
    if dil == "tr":
        metin = metin.replace("I", "ı").replace("İ", "i")
    else:
        metin = metin.replace("İ", "i")
    metin = metin.lower().replace("̇", "")
    return metin


def metin_temizle(metin, kisaltma_ac=True, dil="en"):
    """Küçük harf, URL/e-posta/telefon/para birimi için özel tokenlar,
    sayı ve noktalama temizliği. dil='tr' Türkçe küçük harf kuralını uygular
    ve İngilizce SMS kısaltmalarını açmaz."""
    metin = kucuk_harf(metin, dil)
    metin = metin.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    metin = metin.replace("#&gt;", "").replace("<#>", " ")

    # kısaltmalar sayılar token'a çevrilmeden önce açılır ('2day' içinde rakam var)
    if kisaltma_ac and dil == "en":
        for desen, karsilik in KISALTMALAR.items():
            metin = re.sub(desen, karsilik, metin)

    metin = EMAIL_RE.sub(" emailtoken ", metin)
    metin = URL_RE.sub(" urltoken ", metin)
    metin = PARA_RE.sub(" paratoken ", metin)
    metin = TR_TEL_RE.sub(" teltoken ", metin)
    metin = TEL_RE.sub(" teltoken ", metin)
    metin = SAYI_RE.sub(" sayitoken ", metin)

    metin = NOKTALAMA_RE.sub(" ", metin)
    metin = metin.replace("_", " ")
    return BOSLUK_RE.sub(" ", metin).strip()


def ipuclarini_maskele_temiz(temiz_metin):
    """Temizlenmiş metinden numara/para/link/e-posta/sayı token'larını siler
    (kısa yol / shortcut analizi için)."""
    kelimeler = [k for k in temiz_metin.split() if k not in OZEL_TOKENLAR]
    return " ".join(kelimeler)


def ipuclarini_maskele_ham(metin):
    """Ham metinden numara/para/link/e-posta ifadelerini siler (Transformer girdisi için)."""
    metin = EMAIL_RE.sub(" ", str(metin))
    metin = URL_RE.sub(" ", metin)
    metin = re.sub(r"[£$€₺]", " ", metin)
    metin = re.sub(r"\d+", " ", metin)
    return BOSLUK_RE.sub(" ", metin).strip()


DIL_MODELI_DOSYASI = MODELLER / "dil_modeli.joblib"
_dil_modeli_onbellek = {}


def dil_modeli_egit(kaydet=True):
    """İngilizce SMS + Türkçe SMS verisiyle karakter n-gram dil tanıma modeli (NB) eğitir.
    Türkçe veri yoksa None döner. Ayrılmış test kümesinde doğruluk ~%99.7."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    tr = turkce_sms_yukle()
    if tr is None:
        return None
    en = sms_yukle()
    df = pd.concat([pd.DataFrame({"x": tr["text"], "y": "tr"}), pd.DataFrame({"x": en["text"], "y": "en"})])
    df = df.drop_duplicates("x")
    model = Pipeline([
        ("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2, sublinear_tf=True)),
        ("clf", MultinomialNB(alpha=0.1)),
    ]).fit(df["x"], df["y"])
    if kaydet:
        import joblib
        MODELLER.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, DIL_MODELI_DOSYASI)
    return model


def _dil_modeli():
    if "m" not in _dil_modeli_onbellek:
        model = None
        try:
            if DIL_MODELI_DOSYASI.exists():
                import joblib
                model = joblib.load(DIL_MODELI_DOSYASI)
            elif TURKCE_SMS_DOSYASI.exists():
                model = dil_modeli_egit()
        except Exception:  # noqa: BLE001
            model = None
        if model is None:          # henüz Türkçe veri yok: önbelleğe alma, sonra tekrar denensin
            return None
        _dil_modeli_onbellek["m"] = model
    return _dil_modeli_onbellek["m"]


def dil_tahmin(metin):
    """'tr' veya 'en'. Türkçe harf varsa doğrudan 'tr'; yoksa karakter n-gram dil modeli
    (Türkçe veri varsa), o da yoksa sık kelime sezgisi kullanılır."""
    m = kucuk_harf(metin, "en")
    if "İ" in str(metin) or re.search(r"[ğış]", m):        # yalnız Türkçeye özgü harfler
        return "tr"
    model = _dil_modeli()
    if model is not None:
        return str(model.predict([str(metin)])[0])
    tr_kelimeler = {"ve", "bir", "bu", "icin", "ile", "mi", "mu", "ne", "da", "de", "cok", "sen", "ben",
                    "degil", "var", "yok", "hemen", "tl", "lira", "tamam", "indirim", "firsat", "ozel",
                    "size", "kadar", "tum", "iptal", "hocam", "abi", "nasil", "simdi", "yarin", "bugun"}
    if re.search(r"[çö]", m):
        return "tr"
    kelimeler = re.findall(r"\w+", m)
    if kelimeler and sum(k in tr_kelimeler for k in kelimeler) / len(kelimeler) >= 0.15:
        return "tr"
    return "en"


# ---------------------------------------------------------------------------
# Geleneksel modeller
# ---------------------------------------------------------------------------
# Hafta 8'de doğrulama kümesinde seçilen parametreler (03 notebook'u bu dosyayı günceller)
SECILEN_PARAM_DOSYASI = SONUCLAR / "hafta8_secilen_parametreler.json"
VARSAYILAN_PARAMLAR = {
    "TF-IDF kelime|Naive Bayes": 0.01,
    "TF-IDF kelime|Logistic Regression": 100.0,
    "TF-IDF kelime|Linear SVM": 1.0,
    "TF-IDF karakter|Logistic Regression": 100.0,
}
# Hafta 10-11 ve demoda kullanılan 4 geleneksel model: (temsil, model, görünen ad, dosya)
KLASIK_SECIM = [
    ("TF-IDF kelime", "Naive Bayes", "TF-IDF kelime + Naive Bayes", "tfidf_kelime_naive_bayes.joblib"),
    ("TF-IDF kelime", "Logistic Regression", "TF-IDF kelime + Logistic Regression", "tfidf_kelime_logistic_regression.joblib"),
    ("TF-IDF kelime", "Linear SVM", "TF-IDF kelime + Linear SVM", "tfidf_kelime_linear_svm.joblib"),
    ("TF-IDF karakter", "Logistic Regression", "TF-IDF karakter + Logistic Regression", "tfidf_karakter_logistic_regression.joblib"),
]


def secilen_parametreler():
    p = dict(VARSAYILAN_PARAMLAR)
    if SECILEN_PARAM_DOSYASI.exists():
        p.update(json.loads(SECILEN_PARAM_DOSYASI.read_text(encoding="utf-8")))
    return p


def temsil_olustur(ad):
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    if ad == "BoW":
        return CountVectorizer(ngram_range=(1, 1), min_df=2)
    if ad == "TF-IDF kelime":
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if ad == "TF-IDF karakter":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    raise ValueError(ad)


def siniflandirici_olustur(ad, p):
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import LinearSVC
    if ad == "Naive Bayes":
        return MultinomialNB(alpha=p)
    if ad == "Logistic Regression":
        return LogisticRegression(C=p, max_iter=3000, class_weight="balanced")
    if ad == "Linear SVM":
        return LinearSVC(C=p, class_weight="balanced")
    raise ValueError(ad)


def klasik_pipeline(temsil, model_ad, param=None):
    from sklearn.pipeline import Pipeline
    if param is None:
        param = secilen_parametreler()[f"{temsil}|{model_ad}"]
    return Pipeline([("vec", temsil_olustur(temsil)), ("clf", siniflandirici_olustur(model_ad, param))])


def skor(pipe, X):
    """ROC-AUC için sürekli skor (olasılık ya da karar fonksiyonu)."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def olasilik(pipe, X):
    """Demo için 0-1 arası spam olasılığı (SVM'de sigmoid ile ölçeklenmiş karar skoru)."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-np.clip(pipe.decision_function(X), -30, 30)))


# ---------------------------------------------------------------------------
# Metrikler
# ---------------------------------------------------------------------------
def metrikler(y, tahmin, s=None):
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    y = np.asarray(y)
    tahmin = np.asarray(tahmin)
    sonuc = {
        "accuracy": accuracy_score(y, tahmin),
        "precision": precision_score(y, tahmin, zero_division=0),
        "recall": recall_score(y, tahmin, zero_division=0),
        "f1": f1_score(y, tahmin, zero_division=0),
        "fpr": float(((tahmin == 1) & (y == 0)).sum() / max(1, (y == 0).sum())),
    }
    if s is not None and len(np.unique(y)) == 2:
        sonuc["roc_auc"] = roc_auc_score(y, s)
        sonuc["pr_auc"] = average_precision_score(y, s)
    return sonuc


def bootstrap_ga(y, tahmin, metrik="f1", n=1000, seed=RANDOM_STATE, s=None):
    """Tabakalı bootstrap ile %95 güven aralığı (sınıf oranı korunur)."""
    from sklearn.metrics import f1_score, recall_score, roc_auc_score
    y = np.asarray(y)
    tahmin = np.asarray(tahmin)
    rng = np.random.default_rng(seed)
    poz, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    degerler = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(poz, len(poz)), rng.choice(neg, len(neg))]) if len(neg) else rng.choice(poz, len(poz))
        if metrik == "f1":
            degerler.append(f1_score(y[idx], tahmin[idx], zero_division=0))
        elif metrik == "recall":
            degerler.append(recall_score(y[idx], tahmin[idx], zero_division=0))
        elif metrik == "roc_auc":
            degerler.append(roc_auc_score(y[idx], np.asarray(s)[idx]))
    return float(np.percentile(degerler, 2.5)), float(np.percentile(degerler, 97.5))


def bootstrap_fark_ga(a, b, n=2000, seed=RANDOM_STATE):
    """Eşleştirilmiş iki 0/1 dizisinin ortalama farkı (a - b) için bootstrap %95 GA."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    farklar = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return float(np.percentile(farklar, 2.5)), float(np.percentile(farklar, 97.5))


def mcnemar_p(dogru_a, dogru_b):
    """Eşleştirilmiş doğru/yanlış vektörleri için kesin (binom) McNemar p-değeri."""
    from scipy.stats import binomtest
    dogru_a = np.asarray(dogru_a, dtype=bool)
    dogru_b = np.asarray(dogru_b, dtype=bool)
    b = int((dogru_a & ~dogru_b).sum())
    c = int((~dogru_a & dogru_b).sum())
    if b + c == 0:
        return 1.0
    return float(binomtest(b, b + c, 0.5).pvalue)
