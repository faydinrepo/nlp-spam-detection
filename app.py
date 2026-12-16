"""
İstenmeyen Mesaj Tespiti (Spam Detection) – Streamlit Canlı Demo
BIL 4129 - Doğal Dil İşlemeye Giriş
"""
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from yardimci import (
    ANA_DIZIN,
    ISLENMIS_VERI,
    RANDOM_STATE,
    SEKILLER,
    SONUCLAR,
    metin_temizle,
    sms_yukle,
    spam_turu_bul,
)

MODELLER_DIZINI = ANA_DIZIN / "models"

ORNEK_MESAJLAR = {
    "Ham SMS (Günlük)": [
        "Hey, are we still meeting at the library around 3 pm today? Let me know if you need the notes.",
        "Just got home safely, thanks for dropping me off! Talk to you tomorrow morning.",
        "Can you pick up some milk and bread on your way back from work?",
        "Sorry I missed your call, I was in a lecture. Everything okay?",
    ],
    "Ödül / Çekiliş (Spam)": [
        "CONGRATULATIONS! You have been selected to win a £1000 cash prize! Claim NOW by calling 09061701461.",
        "URGENT! Your mobile number has won £2000 in our weekly draw! Text WIN to 80082 to claim your bonus.",
        "You are our lucky winner of a brand new holiday voucher! Call 08712300220 before 8pm today.",
        "2nd attempt to contact you! You have been awarded a £500 gift card. Claim at http://www.prize-claim-now.com",
    ],
    "Arkadaşlık / Sohbet (Spam)": [
        "Lonely tonight? Hot local singles are waiting to chat with you! Text DATE to 89070 now (150p/msg).",
        "Hi babe, u looked lonely earlier. Want to meet up for some fun? Reply CHAT to 88066!",
        "Someone who knows u has a secret crush on u! Find out who they are, call 09066364589.",
        "Meet naughty girls in your area tonight! Send FLIRT to 84484 to start chatting.",
    ],
    "Abonelik / İçerik (Spam)": [
        "Get the latest polyphonic ringtones and wallpapers delivered to your phone! Reply POLY to 82468. £3/wk.",
        "Welcome to MusicClub! Download 3 new MP3 tones every week for £1.50/msg. Text STOP to unsubscribe.",
        "Free logo & ringtone pack waiting for your Nokia! Text TONE to 87066 now to activate your subscription.",
        "Your mobile game club membership is ready! Unlimited downloads at £4.50/wk, reply PLAY to 85233.",
    ],
    "Görülmeyen: Sahte Kargo / Phishing": [
        "Your parcel delivery failed due to unpaid customs fee ($2.99). Verify your card immediately at https://track-parcel-confirm.biz",
        "FedEx Alert: Your package #FX9281 is held at the warehouse. Confirm your home address here: https://fedex-reschedule-info.com",
        "Security Notice: Unusual sign-in detected on your bank account. Log in within 2 hours to avoid suspension: https://secure-auth-login.net",
        "Tax Refund Notification: You are eligible for a $412.50 rebate. Submit your bank details at https://irs-refund-portal.org",
    ],
    "Enron E-posta (Spam)": [
        "Subject: Cheap prescription meds online\nSave up to 80% on pharmacy orders today! Fast discreet shipping worldwide, no prescription needed.",
        "Subject: Guaranteed business loan approval\nLow interest rates for all credit scores! Apply online in 2 minutes and receive up to $50,000 tomorrow.",
        "Subject: Exclusive Rolex & Omega replicas\nLuxury watches starting at $99 with free express shipping. Limited stock available, order now!",
        "Subject: Work from home and earn $3,500 weekly\nNo experience required. Start your own online business today and achieve financial freedom.",
    ],
}

KLASIK_TANIMLAR = [
    ("TF-IDF karakter + Logistic Regression", "tfidf_karakter_logistic_regression.joblib"),
    ("TF-IDF kelime + Logistic Regression", "tfidf_kelime_logistic_regression.joblib"),
    ("TF-IDF kelime + Linear SVM", "tfidf_kelime_linear_svm.joblib"),
    ("TF-IDF kelime + Naive Bayes", "tfidf_kelime_naive_bayes.joblib"),
]


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def _klasik_pipeline_uret(ad: str) -> Pipeline:
    if ad == "TF-IDF karakter + Logistic Regression":
        return Pipeline([
            ("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced")),
        ])
    if ad == "TF-IDF kelime + Logistic Regression":
        return Pipeline([
            ("vec", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced")),
        ])
    if ad == "TF-IDF kelime + Linear SVM":
        return Pipeline([
            ("vec", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LinearSVC(C=1.0, class_weight="balanced")),
        ])
    if ad == "TF-IDF kelime + Naive Bayes":
        return Pipeline([
            ("vec", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", MultinomialNB(alpha=0.05)),
        ])
    raise ValueError(f"Bilinmeyen klasik model: {ad}")


def _bulut_sms_egitim_verisi() -> pd.DataFrame:
    hazir_yol = ISLENMIS_VERI / "sms_hazir.csv"
    if hazir_yol.exists():
        df = pd.read_csv(hazir_yol)
        return df[df["bolum"] == "train"].reset_index(drop=True)

    df = sms_yukle().drop_duplicates("text").reset_index(drop=True)
    df["spam_turu"] = np.where(df["label"] == "spam", df["text"].map(spam_turu_bul), "-")
    df["temiz"] = df["text"].map(metin_temizle)
    df = df[df["temiz"].str.len() > 0].reset_index(drop=True)
    strat = df["label"] + "_" + df["spam_turu"]
    tr, _ = train_test_split(df, test_size=0.30, stratify=strat, random_state=RANDOM_STATE)
    return tr.reset_index(drop=True)


@st.cache_resource(show_spinner="Geleneksel modeller yükleniyor...")
def klasik_modelleri_yukle():
    modeller = {}
    eksikler = [
        (ad, dosya)
        for ad, dosya in KLASIK_TANIMLAR
        if not (MODELLER_DIZINI / dosya).exists()
    ]
    tr_df = _bulut_sms_egitim_verisi() if eksikler else None
    for ad, dosya in KLASIK_TANIMLAR:
        yol = MODELLER_DIZINI / dosya
        if yol.exists():
            modeller[ad] = (joblib.load(yol), "Disk (.joblib)")
        else:
            pipe = _klasik_pipeline_uret(ad)
            pipe.fit(tr_df["temiz"], (tr_df["label"] == "spam").astype(int))
            modeller[ad] = (pipe, "Bellek (SMS train)")
    return modeller


@st.cache_resource(show_spinner="Transformer modelleri yükleniyor...")
def transformer_modelleri_yukle():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging as hf_logging
        hf_logging.set_verbosity_error()
    except ImportError:
        return {}, "cpu"

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    yuklenen = {}
    adaylar = [
        ("DistilBERT", MODELLER_DIZINI / "distilbert_best", os.environ.get("DISTILBERT_REPO", "").strip()),
        ("BERT", MODELLER_DIZINI / "bert_best", os.environ.get("BERT_REPO", "").strip()),
    ]
    for ad, yerel_yol, repo_id in adaylar:
        kaynak = None
        yerel_mi = False
        if (yerel_yol / "config.json").exists():
            kaynak = str(yerel_yol)
            yerel_mi = True
        elif repo_id:
            kaynak = repo_id
        if not kaynak:
            continue
        try:
            tok = AutoTokenizer.from_pretrained(kaynak, local_files_only=yerel_mi)
            mod = AutoModelForSequenceClassification.from_pretrained(
                kaynak, num_labels=2, use_kernels=False, local_files_only=yerel_mi
            ).to(cihaz)
            mod.eval()
            yuklenen[ad] = (tok, mod, "Yerel" if yerel_mi else "HF Hub")
        except Exception:
            continue
    return yuklenen, cihaz


def tahmin_yap(metin: str, klasik_modeller: dict, transformer_modeller: dict, cihaz: str) -> pd.DataFrame:
    temiz = metin_temizle(metin)
    satirlar = []

    for ad, (pipe, kaynak) in klasik_modeller.items():
        t0 = time.perf_counter()
        pred = int(pipe.predict([temiz])[0])
        if hasattr(pipe, "predict_proba"):
            prob = float(pipe.predict_proba([temiz])[0, 1])
        else:
            prob = _sigmoid(float(pipe.decision_function([temiz])[0]))
        sure_ms = (time.perf_counter() - t0) * 1000
        satirlar.append({
            "Model": ad,
            "Yaklaşım": "Geleneksel",
            "Tahmin": "SPAM" if pred == 1 else "HAM",
            "Spam Olasılığı (%)": round(prob * 100, 2),
            "Süre (ms)": round(sure_ms, 2),
            "Kaynak": kaynak,
        })

    if transformer_modeller:
        import torch
        for ad, (tok, mod, kaynak) in transformer_modeller.items():
            t0 = time.perf_counter()
            enc = tok(metin, truncation=True, padding="max_length", max_length=128, return_tensors="pt")
            with torch.no_grad():
                logits = mod(
                    input_ids=enc["input_ids"].to(cihaz),
                    attention_mask=enc["attention_mask"].to(cihaz),
                ).logits
            prob = float(torch.softmax(logits.float(), dim=-1)[0, 1].cpu().item())
            pred = 1 if prob >= 0.5 else 0
            sure_ms = (time.perf_counter() - t0) * 1000
            satirlar.append({
                "Model": ad,
                "Yaklaşım": "Transformer",
                "Tahmin": "SPAM" if pred == 1 else "HAM",
                "Spam Olasılığı (%)": round(prob * 100, 2),
                "Süre (ms)": round(sure_ms, 2),
                "Kaynak": f"{kaynak} ({cihaz})",
            })

    return pd.DataFrame(satirlar)


def main():
    st.set_page_config(
        page_title="Spam Detection – Canlı Demo",
        layout="wide",
    )

    st.title("İstenmeyen Mesaj Tespiti (Spam Detection)")
    st.caption("BIL 4129 – Doğal Dil İşlemeye Giriş | Geleneksel ML (BoW/TF-IDF) vs. Transformer (DistilBERT, BERT)")

    klasik_modeller = klasik_modelleri_yukle()
    transformer_modeller, cihaz = transformer_modelleri_yukle()

    sekme1, sekme2 = st.tabs(["Canlı Tahmin & Karşılaştırma", "Deneysel Sonuçlar (Hafta 8–11)"])

    with sekme1:
        st.subheader("Örnek Mesajlar")
        kolonlar = st.columns(3)
        if "girdi_metin" not in st.session_state:
            st.session_state["girdi_metin"] = ORNEK_MESAJLAR["Ödül / Çekiliş (Spam)"][0]

        for idx, (etiket, icerikler) in enumerate(ORNEK_MESAJLAR.items()):
            if kolonlar[idx % 3].button(etiket, use_container_width=True):
                sayac_key = f"ornek_idx_{idx}"
                mevcut = st.session_state.get(sayac_key, -1)
                yeni_idx = (mevcut + 1) % len(icerikler)
                # Ekrandaki mevcut metinle aynı denk gelirse bir sonrakine geç
                if icerikler[yeni_idx] == st.session_state["girdi_metin"] and len(icerikler) > 1:
                    yeni_idx = (yeni_idx + 1) % len(icerikler)
                st.session_state[sayac_key] = yeni_idx
                st.session_state["girdi_metin"] = icerikler[yeni_idx]

        metin = st.text_area(
            "Analiz edilecek SMS veya e-posta metni:",
            key="girdi_metin",
            height=130,
        )

        if st.button("Analiz Et", type="primary"):
            if not metin.strip():
                st.warning("Lütfen analiz için boş olmayan bir metin girin.")
            else:
                temiz = metin_temizle(metin)
                kural_turu = spam_turu_bul(metin)
                sonuc_df = tahmin_yap(metin, klasik_modeller, transformer_modeller, cihaz)

                c1, c2 = st.columns([2, 1])
                c1.info(f"**Ön işlenmiş metin (`metin_temizle`):** `{temiz}`")
                c2.info(f"**Kural tabanlı tür eşleşmesi:** `{kural_turu}`")

                st.dataframe(sonuc_df, use_container_width=True, hide_index=True)

                grafik_df = sonuc_df.set_index("Model")[["Spam Olasılığı (%)"]]
                st.bar_chart(grafik_df, height=280)

                if not transformer_modeller:
                    st.caption(
                        "Not: Yerel `models/distilbert_best/` veya `models/bert_best/` ağırlıkları bulunamadığı için "
                        "bu ortamda yalnızca geleneksel modeller çalışmaktadır (opsiyonel olarak `DISTILBERT_REPO` / "
                        "`BERT_REPO` ortam değişkenleri tanımlanabilir)."
                    )

    with sekme2:
        ozet_yol = SONUCLAR / "hafta11_ozet_karsilastirma.csv"
        maliyet_yol = SONUCLAR / "hafta11_hiz_maliyet.csv"
        if ozet_yol.exists():
            st.subheader("Birleşik Performans Karşılaştırması")
            st.dataframe(pd.read_csv(ozet_yol).round(4), use_container_width=True, hide_index=True)
        if maliyet_yol.exists():
            st.subheader("Hız, Bellek ve Maliyet Karşılaştırması")
            st.dataframe(pd.read_csv(maliyet_yol).round(4), use_container_width=True, hide_index=True)

        g1 = SEKILLER / "hafta11_genel_karsilastirma.png"
        g2 = SEKILLER / "hafta11_hiz_maliyet_f1.png"
        if g1.exists() or g2.exists():
            col_a, col_b = st.columns(2)
            if g1.exists():
                col_a.image(str(g1), caption="Standart SMS, Görülmeyen Spam ve Enron F1 Karşılaştırması")
            if g2.exists():
                col_b.image(str(g2), caption="Hız / Boyut vs. Başarı Ödünleşimi")


if __name__ == "__main__":
    main()
