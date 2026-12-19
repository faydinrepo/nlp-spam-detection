"""
İstenmeyen Mesaj Tespiti (Spam Detection) – Streamlit Canlı Demo
BIL 4129 - Doğal Dil İşlemeye Giriş

Çalıştırma: streamlit run app.py

Sekmeler
- Mesaj Analizi: tek mesaj, karar kartı, "neden spam?" açıklaması, model ayrıntıları
- Canlı Telefon Simülasyonu: ayarlanabilir aralıkla gelen mesajlar, anlık etiketleme, sonda başarı raporu
- Deneysel Sonuçlar: rapordaki tablo ve grafikler
"""
import html
import os
import random
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

from arayuz_stil import ARKA, CSS, ETIKET, KOYU, RENK, hero, istat, karar_karti, telefon
from yardimci import (ANA_DIZIN, ISLENMIS_VERI, KLASIK_SECIM, MODELLER, RANDOM_STATE, SEKILLER, SONUCLAR, dil_tahmin,
                      klasik_pipeline, metin_temizle, olasilik, sms_yukle, spam_turu_bul, turkce_sms_indir,
                      turkce_sms_yukle)

SPAM_ESIK, OLABILIR_ESIK = 0.70, 0.30     # ortalama olasılık: >= %70 spam, %30–70 spam olabilir, < %30 spam değil
DIL_ADI = {"en": "İngilizce", "tr": "Türkçe"}
ACIKLAMA_MODELI = "TF-IDF kelime + Logistic Regression"
TOKEN_ADI = {"teltoken": "[telefon no / uzun sayı]", "paratoken": "[para tutarı]", "urltoken": "[link]",
             "emailtoken": "[e-posta adresi]", "sayitoken": "[sayı]"}
TUR_ETIKETLERI = {"odul_cekilis": "Ödül / Çekiliş", "arkadaslik_sohbet": "Arkadaşlık / Sohbet",
                  "abonelik_icerik": "Abonelik / İçerik", "kampanya_reklam": "Kampanya / Reklam", "diger": "Diğer"}

ORNEK_MESAJLAR = {
    "İngilizce · normal": [
        "Hey, are we still meeting at the library around 3 pm today? Let me know if you need the notes.",
        "Can you pick up some milk and bread on your way back from work?",
    ],
    "İngilizce · ödül spam'i": [
        "CONGRATULATIONS! You have been selected to win a £1000 cash prize! Claim NOW by calling 09061701461.",
        "URGENT! Your mobile number has won £2000 in our weekly draw! Text WIN to 80082 to claim your bonus.",
    ],
    "İngilizce · arkadaşlık / abonelik spam'i": [
        "Lonely tonight? Hot local singles are waiting to chat with you! Text DATE to 89070 now (150p/msg).",
        "Get the latest polyphonic ringtones and wallpapers delivered to your phone! Reply POLY to 82468. £3/wk.",
    ],
    "Görülmeyen tür · phishing": [
        "Your parcel delivery failed due to unpaid customs fee ($2.99). Verify your card immediately at https://track-parcel-confirm.biz",
        "Your account has been locked. Please confirm your identity to restore access.",
    ],
    "E-posta (alan dışı)": [
        "Subject: Cheap prescription meds online\nSave up to 80% on pharmacy orders today! Fast discreet shipping worldwide, no prescription needed.",
        "Subject: Meeting moved\nThe gas trading review is moved to Thursday 10:30 in room 3125. Please bring the Q3 numbers.",
    ],
    "Türkçe · kampanya spam'i": [
        "%50 INDIRIM! Tum urunlerde sadece bu hafta gecerli kampanya. Detaylar: www.ornekmagaza.com Iptal icin RET yaz 3434",
        "Size özel 25.000 TL ihtiyaç kredisi onaylandı! Faizsiz kullanmak için EVET yazıp 4455'e gönderin.",
    ],
    "Türkçe · dolandırıcılık (görülmeyen tür)": [
        "TEBRİKLER! 5000 TL değerinde hediye çeki kazandınız. Ödülünüzü almak için hemen tıklayın: http://odul-kazan.com",
        "Hesabınız askıya alındı, şifrenizi doğrulamazsanız kapatılacaktır.",
    ],
    "Türkçe · normal": [
        "Akşam 7'de kütüphanede buluşuyor muyuz? Notları getirmeyi unutma.",
        "Faturayı ödedim, 450 TL tuttu. Dekontu sana attım.",
    ],
}


# ---------------------------------------------------------------------------
# Veri bölmeleri (notebook'larla birebir aynı: 02 ve 07)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def sms_bolmeleri():
    hazir = ISLENMIS_VERI / "sms_hazir.csv"
    if hazir.exists():
        df = pd.read_csv(hazir)
        return df[df.bolum == "train"], df[df.bolum == "test"]
    df = sms_yukle().drop_duplicates("text").reset_index(drop=True)
    df["spam_turu"] = np.where(df["label"] == "spam", df["text"].map(spam_turu_bul), "-")
    df["temiz"] = df["text"].map(metin_temizle)
    df = df[df["temiz"].str.len() > 0].reset_index(drop=True)
    strat = df["label"] + "_" + df["spam_turu"]
    egitim, gecici = train_test_split(df, test_size=0.30, stratify=strat, random_state=RANDOM_STATE)
    _, test = train_test_split(gecici, test_size=0.50, stratify=strat.loc[gecici.index], random_state=RANDOM_STATE)
    return egitim, test


@st.cache_data(show_spinner=False)
def turkce_bolmeleri():
    turkce_sms_indir()
    df = turkce_sms_yukle()
    if df is None:
        return None, None
    df = df.drop_duplicates("text").reset_index(drop=True)
    df["y"] = (df["label"] == "spam").astype(int)
    df["temiz"] = df["text"].map(lambda t: metin_temizle(t, dil="tr"))
    df = df[df["temiz"].str.len() > 0].reset_index(drop=True)
    egitim, gecici = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=RANDOM_STATE)
    _, test = train_test_split(gecici, test_size=0.50, stratify=gecici["y"], random_state=RANDOM_STATE)
    return egitim, test


@st.cache_data(show_spinner=False)
def uretilmis_mesajlar():
    yol = ANA_DIZIN / "demo" / "uretilmis_mesajlar.csv"
    return pd.read_csv(yol) if yol.exists() else pd.DataFrame(columns=["dil", "label", "text"])


# ---------------------------------------------------------------------------
# Modeller
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Türkçe veri ve dil tanıma modeli hazırlanıyor...")
def turkce_hazirla():
    from yardimci import _dil_modeli
    turkce_sms_indir()
    return _dil_modeli() is not None


@st.cache_resource(show_spinner="Geleneksel modeller yükleniyor...")
def klasik_modelleri_yukle(dil):
    """Diskte kayıtlı model varsa onu, yoksa aynı eğitim kümesiyle bellekte eğitilmiş modeli döndürür."""
    on_ek = "tr_" if dil == "tr" else ""
    modeller, egitim = {}, None
    for temsil, model_ad, ad, dosya in KLASIK_SECIM:
        yol = MODELLER / (on_ek + dosya)
        if yol.exists():
            modeller[ad] = (joblib.load(yol), "Disk")
            continue
        if egitim is None:
            egitim = turkce_bolmeleri()[0] if dil == "tr" else sms_bolmeleri()[0]
        if egitim is None:
            return {}
        pipe = klasik_pipeline(temsil, model_ad).fit(egitim["temiz"], (egitim["label"] == "spam").astype(int))
        modeller[ad] = (pipe, "Bellek")
    return modeller


@st.cache_resource(show_spinner="Transformer modelleri yükleniyor...")
def transformer_modelleri_yukle(dil):
    try:
        import transformer_yardimci as ty
    except Exception:  # noqa: BLE001
        return {}
    if not ty.TORCH_VAR:
        return {}
    adaylar = ([("Türkçe BERT", MODELLER / "turkbert_best", os.environ.get("TURKBERT_REPO", "").strip())] if dil == "tr" else
               [("DistilBERT", MODELLER / "distilbert_best", os.environ.get("DISTILBERT_REPO", "").strip()),
                ("BERT", MODELLER / "bert_best", os.environ.get("BERT_REPO", "").strip())])
    yuklenen = {}
    for ad, yerel, repo in adaylar:
        kaynak = yerel if (yerel / "config.json").exists() else (repo or None)
        if not kaynak:
            continue
        try:
            tok, mod = ty.model_yukle(kaynak)
            mod.to(ty.cihaz()).eval()
            ty.tahmin_olasilik(mod, tok, ["isinma mesaji / warm-up message"])   # ilk GPU çağrısı yavaş: önceden ısıt
            yuklenen[ad] = (tok, mod, "Yerel" if kaynak == yerel else "HF Hub")
        except Exception:  # noqa: BLE001
            continue
    return yuklenen


def modeller(dil):
    """(klasik, transformer, uyari). Türkçe model yoksa İngilizce modellere düşer ve uyarı döner."""
    klasik = klasik_modelleri_yukle(dil)
    if dil == "tr" and not klasik:
        return klasik_modelleri_yukle("en"), transformer_modelleri_yukle("en"), True
    return klasik, transformer_modelleri_yukle(dil), False


def olasiliklar(metinler, dil, klasik, transformer):
    """{model_adı: (olasılık dizisi, yaklaşım, süre_ms)}"""
    temiz = [metin_temizle(m, dil=dil) for m in metinler]
    sonuc = {}
    for ad, (pipe, _) in klasik.items():
        t0 = time.perf_counter()
        sonuc[ad] = (olasilik(pipe, temiz), "Geleneksel", (time.perf_counter() - t0) * 1000)
    if transformer:
        import transformer_yardimci as ty
        for ad, (tok, mod, _) in transformer.items():
            t0 = time.perf_counter()
            sonuc[ad] = (ty.tahmin_olasilik(mod, tok, list(metinler))[0], "Transformer", (time.perf_counter() - t0) * 1000)
    return sonuc


def karar_ver(p):
    return "spam" if p >= SPAM_ESIK else ("olabilir" if p >= OLABILIR_ESIK else "degil")


# ---------------------------------------------------------------------------
# Açıklama: hangi kelimeler kararı etkiledi?
# ---------------------------------------------------------------------------
def kelime_katkilari(metin, dil, klasik):
    """TF-IDF kelime + LR modelinde her özelliğin katkısı = tf-idf değeri × katsayı."""
    if ACIKLAMA_MODELI not in klasik:
        return [], ""
    pipe = klasik[ACIKLAMA_MODELI][0]
    vec, clf = pipe.named_steps["vec"], pipe.named_steps["clf"]
    temiz = metin_temizle(metin, dil=dil)
    X = vec.transform([temiz]).tocsr()
    isimler = vec.get_feature_names_out()
    katki = [(isimler[j], float(v * clf.coef_[0][j])) for j, v in zip(X.indices, X.data)]
    return sorted(katki, key=lambda x: -abs(x[1])), temiz


TR_DOLGU = {"ve", "bir", "bu", "da", "de", "ile", "için", "icin", "mi", "mı", "ne", "o", "şu", "su", "ben", "sen", "siz",
            "biz", "size", "sizi", "sizin", "her", "çok", "cok", "daha", "en", "gibi", "ama", "veya", "ki", "ya"}


def anlamli(ozellik):
    """Açıklamada gösterilecek mi? Yalnızca dolgu kelimelerinden oluşan özellikler gösterilmez."""
    return any(k not in ENGLISH_STOP_WORDS and k not in TR_DOLGU and len(k) > 1 for k in ozellik.split())


@st.cache_data(show_spinner=False)
def link_istatistigi(dil):
    """Eğitim kümesinde link içeren (spam, normal) mesaj sayısı."""
    egitim = turkce_bolmeleri()[0] if dil == "tr" else sms_bolmeleri()[0]
    if egitim is None:
        return 0, 0
    linkli = egitim[egitim["temiz"].str.contains("urltoken")]
    return int((linkli["label"] == "spam").sum()), int((linkli["label"] != "spam").sum())


def okunur(ozellik):
    return " ".join(TOKEN_ADI.get(k, k) for k in ozellik.split())


def neden_kisa(metin, dil, klasik, n=2):
    katki, _ = kelime_katkilari(metin, dil, klasik)
    pozitif = [okunur(o) for o, k in katki if k > 0.3 and anlamli(o)][:n]
    return ", ".join(pozitif)


def vurgulu_metin(temiz, katki):
    tekli = {o: k for o, k in katki if " " not in o}
    en_buyuk = max([abs(k) for k in tekli.values()] + [1e-9])
    parcalar = []
    for kelime in temiz.split():
        k = tekli.get(kelime, 0.0)
        gorunen = html.escape(TOKEN_ADI.get(kelime, kelime))
        if abs(k) < 0.05:
            parcalar.append(f'<span class="kelime">{gorunen}</span>')
            continue
        alfa = 0.15 + 0.65 * abs(k) / en_buyuk
        renk = f"rgba(214,69,69,{alfa:.2f})" if k > 0 else f"rgba(46,139,87,{alfa:.2f})"
        parcalar.append(f'<span class="kelime" style="background:{renk}" title="katkı {k:+.2f}">{gorunen}</span>')
    return " ".join(parcalar)


# ---------------------------------------------------------------------------
# Sekme 1: Mesaj analizi
# ---------------------------------------------------------------------------
def ornek_sec():
    secim = st.session_state.get("ornek_secim")
    if secim and secim in st.session_state["_ornek_harita"]:
        st.session_state["girdi_metin"] = st.session_state["_ornek_harita"][secim]


def analiz_sekmesi():
    harita = {f"{k} — {m[:55].replace(chr(10), ' ')}…": m for k, ms in ORNEK_MESAJLAR.items() for m in ms}
    st.session_state["_ornek_harita"] = harita
    if "girdi_metin" not in st.session_state:
        st.session_state["girdi_metin"] = ORNEK_MESAJLAR["İngilizce · ödül spam'i"][0]

    sol, sag = st.columns([1.05, 1], gap="large")
    with sol:
        st.selectbox("Hazır örnek", list(harita), index=None, placeholder="Bir örnek seçin veya aşağıya kendi mesajınızı yazın",
                     key="ornek_secim", on_change=ornek_sec)
        metin = st.text_area("Mesaj", key="girdi_metin", height=150, placeholder="SMS veya e-posta metni...")
        a1, a2 = st.columns([1, 1.4])
        dil_secim = a2.radio("Dil", ["Otomatik", "İngilizce", "Türkçe"], horizontal=True, label_visibility="collapsed")
        if a1.button("Analiz Et", type="primary", width="stretch"):
            if not metin.strip():
                st.warning("Lütfen bir mesaj yazın.")
            else:
                dil = {"İngilizce": "en", "Türkçe": "tr"}.get(dil_secim) or dil_tahmin(metin)
                klasik, transformer, dusuldu = modeller(dil)
                model_dil = "en" if dusuldu else dil
                ol = olasiliklar([metin], model_dil, klasik, transformer)
                katki, temiz = kelime_katkilari(metin, model_dil, klasik)
                st.session_state["son_analiz"] = dict(metin=metin, dil=dil, dusuldu=dusuldu, ol=ol, katki=katki, temiz=temiz)

    sonuc = st.session_state.get("son_analiz")
    with sag:
        if not sonuc:
            st.markdown('<div class="kart-acik" style="margin-top:1.8rem">Mesajı yazıp <b>Analiz Et</b>\'e basın. '
                        'Karar, bütün modellerin spam olasılıklarının ortalamasıyla verilir: '
                        f'<span style="color:{RENK["spam"]}"><b>%70 ve üstü spam</b></span>, '
                        f'<span style="color:{RENK["olabilir"]}"><b>%30–70 spam olabilir</b></span>, '
                        f'<span style="color:{RENK["degil"]}"><b>%30 altı spam değil</b></span>.</div>',
                        unsafe_allow_html=True)
            return
        ort = float(np.mean([v[0][0] for v in sonuc["ol"].values()]))
        spam_diyen = sum(v[0][0] >= 0.5 for v in sonuc["ol"].values())
        st.markdown(karar_karti(karar_ver(ort), ort, spam_diyen, len(sonuc["ol"]), DIL_ADI[sonuc["dil"]]), unsafe_allow_html=True)
        st.write("")
        tur = TUR_ETIKETLERI.get(spam_turu_bul(sonuc["metin"], sonuc["dil"]), "-")
        st.markdown(f'<span class="mini" >Kural tabanlı tür: {tur}</span>'
                    f'<span class="mini" >{len(sonuc["ol"])} model</span>', unsafe_allow_html=True)
        if sonuc["dusuldu"]:
            st.warning("Türkçe model bulunamadı; İngilizce modeller kullanıldı. Bu modeller Türkçe kelimeleri tanımaz, "
                       "yalnızca numara/link/tutar gibi ipuçlarına bakar.")
        if sonuc["dil"] == "en" and (sonuc["metin"].lstrip().lower().startswith("subject:") or len(sonuc["metin"]) > 250):
            st.info("E-posta benzeri metin: SMS ile eğitilen modeller e-postalarda rastgele düzeyindedir (Rapor, Bölüm 6.6).")

    # Neden?
    st.markdown('<div class="bolum-baslik">Neden bu karar?</div>', unsafe_allow_html=True)
    katki = sonuc["katki"]
    if katki:
        pozitif = [(o, k) for o, k in katki if k > 0.1 and anlamli(o)][:6]
        negatif = [(o, k) for o, k in katki if k < -0.1 and anlamli(o)][:4]
        c1, c2 = st.columns([1.5, 1], gap="large")
        with c1:
            st.markdown(f'<div class="kart metin-kutu">{vurgulu_metin(sonuc["temiz"], katki)}</div>', unsafe_allow_html=True)
            st.markdown('<div class="aciklama" style="margin-top:0.4rem">Model mesajı temizlenmiş haliyle görür. '
                        'Kırmızı kelimeler kararı spam yönüne, yeşil kelimeler normal yönüne iter; renk koyulaştıkça etki artar.</div>',
                        unsafe_allow_html=True)
        with c2:
            cip = 'class="mini mono" style="background:{};color:{};border-color:{}55"'
            cipler = "".join(f'<span {cip.format(ARKA["spam"], KOYU["spam"], RENK["spam"])}>{html.escape(okunur(o))} +{k:.2f}</span>' for o, k in pozitif)
            cipler += "".join(f'<span {cip.format(ARKA["degil"], KOYU["degil"], RENK["degil"])}>{html.escape(okunur(o))} {k:.2f}</span>' for o, k in negatif)
            st.markdown(f'<div class="kart"><b>En etkili ifadeler</b><div style="margin-top:0.6rem">{cipler or "Belirgin bir ifade yok."}</div>'
                        f'<div class="aciklama" style="margin-top:0.5rem">Kaynak: {ACIKLAMA_MODELI} katsayıları × TF-IDF değerleri</div></div>',
                        unsafe_allow_html=True)
        if any(o == "urltoken" for o, _ in pozitif[:3]):
            link_s, link_h = link_istatistigi("en" if sonuc["dusuldu"] else sonuc["dil"])
            if link_s + link_h:
                st.info(f"Mesajdaki link kararı spam yönüne itiyor: eğitim verisinde link içeren {link_s + link_h} mesajın "
                        f"{link_s} tanesi spam. Geleneksel modeller bu yüzden linki tek başına güçlü bir spam işareti sayıyor "
                        "(kısa yol öğrenmesi, Rapor Bölüm 6.5). BERT modelleri cümlenin geri kalanına da baktığı için bu tuzağa daha az düşüyor; "
                        "aşağıdaki Model ayrıntıları bölümünden karşılaştırabilirsiniz.")

    else:
        st.markdown('<div class="kart-acik">Bu mesajdaki kelimelerin hiçbiri kelime modelinin eğitimde gördüğü sözlükte yok, '
                    'bu yüzden kelime bazlı açıklama çıkarılamıyor. Karar ağırlıkla karakter n-gram ve BERT modellerinden '
                    'geliyor. Bu durum, eğitimde hiç görülmemiş yeni spam türlerinin neden zor yakalandığını da gösteriyor.</div>',
                    unsafe_allow_html=True)

    with st.expander("Model ayrıntıları"):
        satirlar = [{"Model": ad, "Yaklaşım": yak, "Spam olasılığı (%)": round(float(p[0]) * 100, 1),
                     "Karar": ETIKET[karar_ver(float(p[0]))], "Süre (ms)": round(ms, 1)}
                    for ad, (p, yak, ms) in sonuc["ol"].items()]
        df = pd.DataFrame(satirlar)
        st.dataframe(df, width="stretch", hide_index=True, column_config={
            "Spam olasılığı (%)": st.column_config.ProgressColumn("Spam olasılığı (%)", format="%.1f%%", min_value=0, max_value=100)})
        grafik = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=22).encode(
            x=alt.X("Spam olasılığı (%):Q", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("Karar:N", scale=alt.Scale(domain=list(ETIKET.values()),
                                                         range=[RENK["spam"], RENK["olabilir"], RENK["degil"]]), legend=None))
        st.altair_chart(grafik.properties(height=max(150, 38 * len(df))), width="stretch")


# ---------------------------------------------------------------------------
# Sekme 2: Canlı telefon simülasyonu
# ---------------------------------------------------------------------------
def mesaj_havuzu(dil, kaynak):
    """[(metin, gercek_etiket, dil, kaynak_adı)]  — yalnızca test kümesi ve üretilmiş mesajlar (eğitim verisi yok)."""
    havuz = []
    if kaynak in ("Test kümesi", "Karışık"):
        if dil == "en":
            _, test = sms_bolmeleri()
            havuz += [(t, l, "en", "SMS test kümesi") for t, l in zip(test["text"], test["label"])]
        else:
            _, test = turkce_bolmeleri()
            if test is not None:
                havuz += [(t, l, "tr", "Türkçe test kümesi") for t, l in zip(test["text"], test["label"])]
    if kaynak in ("Üretilmiş mesajlar", "Karışık"):
        u = uretilmis_mesajlar()
        u = u[u["dil"] == dil]
        havuz += [(t, l, dil, "Üretilmiş mesaj") for t, l in zip(u["text"], u["label"])]
    return havuz


def plan_olustur(sure, aralik, dil_secim, kaynak, spam_orani, karar_modeli, tohum):
    rng = random.Random(tohum)
    n = max(1, int(sure // aralik))
    diller = {"Türkçe": ["tr"], "İngilizce": ["en"], "Karışık": ["tr", "en"]}[dil_secim]
    havuzlar = {}
    for d in diller:
        h = mesaj_havuzu(d, kaynak)
        if kaynak == "Karışık":   # iki kaynaktan da eşit şans: üretilmişleri test kümesi kadar ağırlıklandır
            uret = [m for m in h if m[3] == "Üretilmiş mesaj"]
            test = [m for m in h if m[3] != "Üretilmiş mesaj"]
            havuzlar[d] = {"spam": ([m for m in test if m[1] == "spam"], [m for m in uret if m[1] == "spam"]),
                           "ham": ([m for m in test if m[1] == "ham"], [m for m in uret if m[1] == "ham"])}
        else:
            havuzlar[d] = {"spam": ([m for m in h if m[1] == "spam"], []), "ham": ([m for m in h if m[1] == "ham"], [])}
    secilen, kullanildi = [], set()
    for _ in range(n):
        d = rng.choice(diller)
        etiket = "spam" if rng.random() < spam_orani else "ham"
        a, b = havuzlar[d][etiket]
        aday_listesi = [x for x in (a, b) if any(m[0] not in kullanildi for m in x)]
        if not aday_listesi:
            continue
        liste = rng.choice(aday_listesi)
        m = rng.choice([m for m in liste if m[0] not in kullanildi])
        kullanildi.add(m[0])
        secilen.append(m)
    if not secilen:
        return []
    # olasılıklar (dile göre toplu)
    plan = [dict(metin=m[0], gercek=m[1], dil=m[2], kaynak=m[3]) for m in secilen]
    for d in set(p["dil"] for p in plan):
        klasik, transformer, dusuldu = modeller(d)
        model_dil = "en" if dusuldu else d
        idx = [i for i, p in enumerate(plan) if p["dil"] == d]
        ol = olasiliklar([plan[i]["metin"] for i in idx], model_dil, klasik, transformer)
        if karar_modeli == "En iyi geleneksel model (TF-IDF karakter + LR)":
            sec = [v[0] for ad, v in ol.items() if ad == "TF-IDF karakter + Logistic Regression"]
        elif karar_modeli == "Transformer (BERT / Türkçe BERT)":
            sec = [v[0] for ad, v in ol.items() if v[1] == "Transformer" and ad != "DistilBERT"] or \
                  [v[0] for v in ol.values() if v[1] == "Transformer"]
        else:
            sec = [v[0] for v in ol.values()]
        if not sec:  # istenen model bu dilde yoksa ortalamaya düş
            sec = [v[0] for v in ol.values()]
        ort = np.mean(sec, axis=0)
        for j, i in enumerate(idx):
            plan[i]["olas"] = float(ort[j])
            plan[i]["karar"] = karar_ver(float(ort[j]))
            plan[i]["neden"] = neden_kisa(plan[i]["metin"], model_dil, klasik) if plan[i]["karar"] != "degil" else ""
    for p in plan:
        p["gonderen"] = ("05** *** ** " if p["dil"] == "tr" else "+44 7*** ***") + f"{rng.randint(10, 99)}"
    return plan


def sim_rapor(plan):
    gercek_spam = [p for p in plan if p["gercek"] == "spam"]
    gercek_ham = [p for p in plan if p["gercek"] == "ham"]
    say = lambda liste, k: sum(p["karar"] == k for p in liste)  # noqa: E731
    tp, ol_s, fn = say(gercek_spam, "spam"), say(gercek_spam, "olabilir"), say(gercek_spam, "degil")
    fp, ol_h, tn = say(gercek_ham, "spam"), say(gercek_ham, "olabilir"), say(gercek_ham, "degil")
    n = len(plan)
    dogru = tp + tn
    kesin = n - ol_s - ol_h
    return dict(n=n, s=len(gercek_spam), h=len(gercek_ham), tp=tp, ol_s=ol_s, fn=fn, fp=fp, ol_h=ol_h, tn=tn,
                kesin_dogruluk=dogru / kesin if kesin else 0.0,
                yakalama=(tp + ol_s) / len(gercek_spam) if gercek_spam else 0.0,
                yanlis_alarm=(fp + ol_h) / len(gercek_ham) if gercek_ham else 0.0,
                spam_dedi=tp + fp)


def simulasyon_sekmesi():
    st.markdown('<div class="baslik-alt">Telefona belirli aralıklarla mesaj gelir; modeller her mesajı anında etiketler. '
                'Süre dolunca gerçek etiketlerle karşılaştırılıp başarı raporu çıkarılır. Mesajlar modellerin eğitimde hiç '
                'görmediği <b>test kümesinden</b> ve/veya bizim yazdığımız <b>üretilmiş mesajlardan</b> gelir.</div>',
                unsafe_allow_html=True)
    sim = st.session_state.get("sim")
    calisiyor = bool(sim) and sim["durum"] == "calisiyor"

    ayar, ekran_alani = st.columns([1.05, 2.25], gap="large")
    with ayar:
        with st.container(border=True):
            st.markdown("**Ayarlar**")
            sure = st.slider("Süre (saniye)", 20, 180, 60, 10, disabled=calisiyor)
            aralik = st.slider("Mesaj aralığı (saniye)", 1, 15, 5, 1, disabled=calisiyor)
            dil_secim = st.radio("Dil", ["Türkçe", "İngilizce", "Karışık"], index=2, horizontal=True, disabled=calisiyor)
            kaynak = st.radio("Mesaj kaynağı", ["Test kümesi", "Üretilmiş mesajlar", "Karışık"], index=2, disabled=calisiyor,
                              help="Test kümesi: modellerin eğitimde görmediği gerçek SMS'ler. Üretilmiş: bizim yazdığımız güncel "
                                   "mesajlar (kargo, banka, bahis dolandırıcılığı...).")
            spam_orani = st.slider("Spam oranı (%)", 10, 80, 40, 5, disabled=calisiyor) / 100
            karar_modeli = st.selectbox("Karar veren model", ["Tüm modellerin ortalaması",
                                                              "En iyi geleneksel model (TF-IDF karakter + LR)",
                                                              "Transformer (BERT / Türkçe BERT)"], disabled=calisiyor)
            st.caption(f"Yaklaşık {max(1, sure // aralik)} mesaj gelecek.")
            b1, b2 = st.columns(2)
            if b1.button("Başlat", type="primary", width="stretch", disabled=calisiyor):
                with st.spinner("Mesajlar hazırlanıyor ve modeller çalıştırılıyor..."):
                    plan = plan_olustur(sure, aralik, dil_secim, kaynak, spam_orani, karar_modeli, time.time())
                if not plan:
                    st.error("Seçilen dil/kaynak için mesaj bulunamadı.")
                else:
                    st.session_state["sim"] = dict(durum="calisiyor", bas=time.time(), sure=sure, aralik=aralik, plan=plan,
                                                   ayar=f"{dil_secim} · {kaynak} · {karar_modeli}")
                    st.rerun()
            if b2.button("Durdur", width="stretch", disabled=not calisiyor):
                sim["durum"] = "bitti"
                sim["durdurma"] = time.time()
                st.rerun()

    @st.fragment(run_every=1.0 if calisiyor else None)
    def canli_ekran():
        sim = st.session_state.get("sim")
        orta, sag = st.columns([1.25, 1.0], gap="large")
        if not sim:
            with orta:
                st.markdown(telefon([], "12:00", "Simülasyon bekleniyor", "Ayarları seçip <b>Başlat</b>'a basın."),
                            unsafe_allow_html=True)
            return
        simdi = sim.get("durdurma", time.time()) if sim["durum"] == "bitti" else time.time()
        gecen = simdi - sim["bas"]
        k = min(len(sim["plan"]), 1 + int(gecen // sim["aralik"]))
        if sim["durum"] == "calisiyor" and (gecen >= sim["sure"] or (k >= len(sim["plan"]) and gecen >= k * sim["aralik"])):
            sim["durum"] = "bitti"
            sim["durdurma"] = time.time()
            st.rerun(scope="app")
        gorunen = []
        for i, p in enumerate(sim["plan"][:k]):
            dk, sn = divmod(int(i * sim["aralik"]), 60)
            gorunen.append(dict(p, saat=f"12:{dk:02d}:{sn:02d}", yeni=(i == k - 1 and sim["durum"] == "calisiyor")))
        sim["gosterilen"] = k
        with orta:
            st.markdown(telefon(gorunen[::-1], time.strftime("%H:%M"), f"{k} mesaj", ""), unsafe_allow_html=True)
        with sag:
            kalan = max(0, int(sim["sure"] - gecen))
            durum = "Çalışıyor" if sim["durum"] == "calisiyor" else "Bitti"
            st.markdown(f"**Durum:** {durum} &nbsp;·&nbsp; kalan **{kalan} sn**")
            st.progress(min(1.0, gecen / sim["sure"]))
            say = {kk: sum(g["karar"] == kk for g in gorunen) for kk in ("spam", "olabilir", "degil")}
            c1, c2 = st.columns(2)
            c1.markdown(istat(k, "gelen mesaj"), unsafe_allow_html=True)
            c2.markdown(istat(say["spam"], "spam", RENK["spam"]), unsafe_allow_html=True)
            c3, c4 = st.columns(2)
            c3.markdown(istat(say["olabilir"], "spam olabilir", RENK["olabilir"]), unsafe_allow_html=True)
            c4.markdown(istat(say["degil"], "spam değil", RENK["degil"]), unsafe_allow_html=True)
            st.caption(sim["ayar"])

    with ekran_alani:
        canli_ekran()

    sim = st.session_state.get("sim")
    if sim and sim["durum"] == "bitti":
        rapor_bolumu(sim["plan"][: sim.get("gosterilen", len(sim["plan"]))])


def rapor_bolumu(plan):
    if not plan:
        return
    r = sim_rapor(plan)
    st.markdown('<div class="bolum-baslik" style="margin-top:2.2rem">Simülasyon raporu</div>', unsafe_allow_html=True)
    cumle = (f"**{r['n']}** mesaj geldi, bunlardan **{r['s']}** tanesi gerçekten spamdi. "
             f"Modeller **{r['spam_dedi']}** mesaja kesin spam dedi: **{r['tp']}** tanesi doğru, **{r['fp']}** tanesi yanlış alarm. "
             f"**{r['ol_s'] + r['ol_h']}** mesaj 'spam olabilir' olarak işaretlendi; bunlardan **{r['ol_s']}** tanesi gerçekten spamdi. "
             f"Kaçırılan spam sayısı: **{r['fn']}**.")
    st.markdown(cumle)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(istat(f"%{r['kesin_dogruluk'] * 100:.0f}", "kesin kararların doğruluğu<br>(spam olabilirler hariç)"), unsafe_allow_html=True)
    k2.markdown(istat(f"%{r['yakalama'] * 100:.0f}", "spam yakalama oranı<br>(spam + spam olabilir)", RENK["spam"]), unsafe_allow_html=True)
    k3.markdown(istat(f"%{r['yanlis_alarm'] * 100:.0f}", "yanlış alarm oranı<br>(normal mesajlarda)", RENK["olabilir"]), unsafe_allow_html=True)
    k4.markdown(istat(r["fn"], "kaçırılan spam", RENK["degil"] if r["fn"] == 0 else RENK["spam"]), unsafe_allow_html=True)
    st.write("")
    tablo = f"""
<table class="karisiklik">
<tr><th></th><th style="color:{KOYU['spam']}">Spam dedi</th><th style="color:{KOYU['olabilir']}">Spam olabilir dedi</th><th style="color:{KOYU['degil']}">Spam değil dedi</th></tr>
<tr><th>Gerçekte spam ({r['s']})</th><td style="background:{ARKA['degil']}"><b>{r['tp']}</b><br>doğru</td><td style="background:{ARKA['olabilir']}"><b>{r['ol_s']}</b><br>şüpheli</td><td style="background:{ARKA['spam']}"><b>{r['fn']}</b><br>kaçırıldı</td></tr>
<tr><th>Gerçekte normal ({r['h']})</th><td style="background:{ARKA['spam']}"><b>{r['fp']}</b><br>yanlış alarm</td><td style="background:{ARKA['olabilir']}"><b>{r['ol_h']}</b><br>şüpheli</td><td style="background:{ARKA['degil']}"><b>{r['tn']}</b><br>doğru</td></tr>
</table>"""
    c1, c2 = st.columns([1.2, 1], gap="large")
    c1.markdown(tablo, unsafe_allow_html=True)
    kaynaklar = pd.Series([p["kaynak"] for p in plan]).value_counts()
    satir = "".join(f'<div style="display:flex;justify-content:space-between;padding:0.35rem 0;border-bottom:1px solid #EEF0F6">'
                    f'<span>{html.escape(k)}</span><b class="mono">{v}</b></div>' for k, v in kaynaklar.items())
    c2.markdown(f'<div class="kart"><b>Mesajların kaynağı</b><div style="margin-top:0.5rem">{satir}</div>'
                '<div class="aciklama" style="margin-top:0.6rem">Hiçbiri modellerin eğitim verisinde yok.</div></div>',
                unsafe_allow_html=True)
    hatalar = [p for p in plan if (p["gercek"] == "spam" and p["karar"] == "degil") or (p["gercek"] == "ham" and p["karar"] != "degil")]
    with st.expander(f"Hatalı ve şüpheli kararlar ({len(hatalar)})"):
        if not hatalar:
            st.write("Hata yok.")
        for p in hatalar:
            ne = "kaçırılan spam" if p["gercek"] == "spam" else ("yanlış alarm" if p["karar"] == "spam" else "normal mesaja 'spam olabilir'")
            st.markdown(f'<span class="mini" >{ne} · %{p["olas"] * 100:.0f} · {p["kaynak"]}</span> '
                        f'{html.escape(p["metin"][:160])}', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sekme 3: Deneysel sonuçlar
# ---------------------------------------------------------------------------
def sonuclar_sekmesi():
    ozet_yol = SONUCLAR / "hafta11_ozet_karsilastirma.csv"
    if ozet_yol.exists():
        oz = pd.read_csv(ozet_yol)
        c = st.columns(4)
        c[0].markdown(istat(f"{oz.sms_f1.min():.2f}–{oz.sms_f1.max():.2f}", "standart SMS testinde F1 (bütün modeller)"), unsafe_allow_html=True)
        c[1].markdown(istat(f"{oz.gorulmeyen_recall_kaybi.clip(lower=0).max() * 100:.1f} puan", "görülmeyen türde en büyük ort. recall kaybı", RENK["olabilir"]), unsafe_allow_html=True)
        c[2].markdown(istat(f"{oz.enron_auc.min():.2f}–{oz.enron_auc.max():.2f}", "e-postada ROC-AUC (rastgele = 0.50)", RENK["spam"]), unsafe_allow_html=True)
        c[3].markdown(istat(f"{oz.enron_f1_uyarlama_200.min():.2f}–{oz.enron_f1_uyarlama_200.max():.2f}", "+200 e-posta ile Enron F1", RENK["degil"]), unsafe_allow_html=True)
        st.write("")
    sekiller = [("hafta11_genel_karsilastirma.png", "Üç testin büyük resmi"),
                ("hafta10_gorulmeyen_recall.png", "Görülmeyen spam türü: aynı test mesajlarında recall"),
                ("hafta11_kisa_yol.png", "Kısa yol analizi: numara / para / link silinince recall"),
                ("hafta10_cross_dataset.png", "SMS → Enron: ROC-AUC ve baz çizgisi"),
                ("hafta10_alan_uyarlama.png", "Alan uyarlama: SMS eğitimine e-posta eklemek"),
                ("hafta11_hiz_maliyet_f1.png", "Aynı donanımda (CPU) hız ve başarı"),
                ("turkce_sonuclar.png", "Türkçe: İngilizce modeller ve Türkçe eğitim")]
    from PIL import Image
    var = [(d, a) for d, a in sekiller if (SEKILLER / d).exists()]
    genis = [(d, a) for d, a in var if Image.open(SEKILLER / d).size[0] > 2.5 * Image.open(SEKILLER / d).size[1]]
    dar = [x for x in var if x not in genis]
    for d, a in genis:                      # yatay geniş grafikler tam genişlikte
        st.image(str(SEKILLER / d), caption=a, width="stretch")
    for i in range(0, len(dar), 2):         # diğerleri ikişerli
        cols = st.columns(2, gap="large")
        for col, (d, a) in zip(cols, dar[i:i + 2]):
            col.image(str(SEKILLER / d), caption=a, width="stretch")
    tablolar = [("Birleşik karşılaştırma", "hafta11_ozet_karsilastirma.csv", {
                    "model": "Model", "tip": "Yaklaşım", "sms_f1": "SMS F1", "sms_roc_auc": "SMS ROC-AUC",
                    "gorulmeyen_recall_kaybi": "Görülmeyen tür recall kaybı", "enron_f1": "Enron F1", "enron_auc": "Enron ROC-AUC",
                    "enron_fpr": "Enron yanlış alarm", "enron_f1_uyarlama_200": "Enron F1 (+200)", "enron_f1_uyarlama_1000": "Enron F1 (+1000)"}),
                ("Hız, bellek ve maliyet", "hafta11_hiz_maliyet.csv", {
                    "model": "Model", "tip": "Yaklaşım", "egitim_sn": "Eğitim (sn)", "cpu_ms_1000_mesaj": "CPU (ms / 1000 mesaj)",
                    "gpu_ms_1000_mesaj": "GPU (ms / 1000 mesaj)", "model_boyut_mb": "Boyut (MB)", "sms_f1": "SMS F1"}),
                ("Türkçe sonuçlar", "turkce_sonuclar.csv", {
                    "model": "Model", "tip": "Yaklaşım", "precision": "Precision", "recall": "Recall", "f1": "F1",
                    "roc_auc": "ROC-AUC", "f1_sablon_bolme": "F1 (şablon bölme)"})]
    for baslik, dosya, kolonlar in tablolar:
        yol = SONUCLAR / dosya
        if yol.exists():
            with st.expander(baslik):
                df = pd.read_csv(yol)
                df = df[[c for c in kolonlar if c in df.columns]].rename(columns=kolonlar)
                st.dataframe(df.round(3), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Spam Tespiti – Canlı Demo", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    turkce_hazirla()
    st.markdown(hero("İstenmeyen Mesaj Tespiti",
                     "Geleneksel makine öğrenmesi (TF-IDF) ve Transformer (BERT) modelleriyle SMS ve e-posta spam tespiti. "
                     "Mesaj yazın, nedenini görün ya da telefona canlı mesaj akışı başlatın.",
                     [("4 geleneksel model", "#8B8BF5"), ("DistilBERT · BERT · Türkçe BERT", "#C08BF5"),
                      ("İngilizce + Türkçe", "#5FD3A0"), ("Eğitimde görülmemiş test mesajları", "#F5C26B")]),
                unsafe_allow_html=True)
    s1, s2, s3 = st.tabs(["Mesaj Analizi", "Canlı Telefon Simülasyonu", "Deneysel Sonuçlar"])
    with s1:
        analiz_sekmesi()
    with s2:
        simulasyon_sekmesi()
    with s3:
        sonuclar_sekmesi()


if __name__ == "__main__":
    main()
