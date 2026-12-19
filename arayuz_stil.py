"""Streamlit demosunun görsel bileşenleri: CSS, başlık, karar kartı, telefon ekranı, rapor kartları."""
import html

RENK = {
    "spam": "#E5484D",
    "olabilir": "#E79D13",
    "degil": "#1A9E5C",
    "lacivert": "#141B34",     # ana metin / koyu zemin
    "vurgu": "#5B5BD6",        # arayüz vurgu rengi (indigo)
    "gri": "#69708A",
    "acik": "#F4F5FA",
    "cizgi": "#E6E8F0",
}
ETIKET = {"spam": "SPAM", "olabilir": "SPAM OLABİLİR", "degil": "SPAM DEĞİL"}
ARKA = {"spam": "#FFF0F0", "olabilir": "#FFF7E6", "degil": "#EAF7F0"}
KOYU = {"spam": "#C2333A", "olabilir": "#A86A00", "degil": "#137A46"}   # açık zemin üstünde okunur metin

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

html, body, .stApp, .stMarkdown, p, label, li, h1, h2, h3, h4, h5, h6, button, input, textarea, select,
[data-baseweb="tab"], [data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"] {{
    font-family: 'Plus Jakarta Sans', sans-serif !important; }}
[data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
.stApp {{ background: #F7F8FC; }}
.block-container {{ padding-top: 1.6rem; max-width: 1240px; }}
[data-testid="stAppDeployButton"], [data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stAppDeployButton"] {{ display: none; }}
h1, h2, h3, h4 {{ color: {RENK['lacivert']}; letter-spacing: -0.02em; font-weight: 800 !important; }}
.mono {{ font-family: 'JetBrains Mono', monospace !important; }}

/* Başlık bandı */
.hero {{ position: relative; overflow: hidden; border-radius: 24px; padding: 2.1rem 2.4rem 1.9rem 2.4rem; margin-bottom: 1.4rem;
         background: radial-gradient(1200px 300px at 85% -20%, rgba(124,124,255,0.55), transparent 60%),
                     linear-gradient(135deg, #141B34 0%, #1E2550 60%, #2B2F6B 100%); color: white; }}
.hero::after {{ content: ""; position: absolute; inset: 0; opacity: 0.18; pointer-events: none;
               background-image: linear-gradient(rgba(255,255,255,0.12) 1px, transparent 1px),
                                 linear-gradient(90deg, rgba(255,255,255,0.12) 1px, transparent 1px);
               background-size: 28px 28px; mask-image: linear-gradient(90deg, transparent, black 70%); }}
.hero-ust {{ font-size: 0.78rem; letter-spacing: 0.14em; color: #B9BCF7; font-weight: 700; }}
.hero h1 {{ color: white !important; font-size: 2.5rem; margin: 0.3rem 0 0.4rem 0; padding: 0; line-height: 1.1; }}
.hero p {{ color: #D5D7F2; font-size: 1.02rem; margin: 0; max-width: 760px; }}
.hero-cipler {{ margin-top: 1.1rem; display: flex; gap: 0.5rem; flex-wrap: wrap; position: relative; z-index: 1; }}
.hero-cip {{ background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.18); border-radius: 999px;
             padding: 0.28rem 0.8rem; font-size: 0.8rem; color: #EEF0FF; font-weight: 600; }}
.hero-cip i {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; font-style: normal; }}

/* Sekmeler: hap görünümü (eski baseweb ve yeni react-aria seçicileri) */
.stTabs [role="tablist"] {{ gap: 6px !important; background: white; padding: 6px; border-radius: 14px;
                           border: 1px solid {RENK['cizgi']}; width: fit-content; box-shadow: 0 4px 14px rgba(20,27,52,0.05); }}
.stTabs [role="tab"] {{ height: 40px; padding: 0 1.15rem !important; border-radius: 10px; color: {RENK['gri']};
                       display: flex; align-items: center; transition: background 0.15s; }}
.stTabs [role="tab"]:hover {{ background: {RENK['acik']}; }}
.stTabs [role="tab"] p {{ font-size: 0.95rem; font-weight: 600; color: {RENK['gri']}; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: {RENK['lacivert']}; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: white !important; }}
.stTabs .react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none !important; }}
.stTabs [role="tablist"]::after, .stTabs [role="tablist"]::before {{ display: none !important; }}
.stTabs [role="tabpanel"] {{ padding-top: 1.4rem; }}

/* Form öğeleri */
.stButton button[kind="primary"] {{ background: linear-gradient(135deg, #5B5BD6, #7C5CE0); border: none; border-radius: 12px;
                                    font-weight: 700; box-shadow: 0 6px 16px rgba(91,91,214,0.32); height: 2.8rem; }}
.stButton button[kind="primary"]:hover {{ filter: brightness(1.07); }}
.stButton button[kind="secondary"] {{ border-radius: 12px; font-weight: 600; height: 2.8rem; }}
.stTextArea textarea {{ border-radius: 14px !important; font-size: 1rem; line-height: 1.5; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 20px !important; background: white; }}
[data-testid="stExpander"] details {{ border-radius: 16px; background: white; border-color: {RENK['cizgi']}; }}
[data-testid="stProgress"] > div > div > div > div {{ background: linear-gradient(90deg, #5B5BD6, #7C5CE0); }}

/* Kartlar */
.baslik-alt {{ color: {RENK['gri']}; font-size: 1rem; margin-bottom: 1.1rem; max-width: 900px; }}
.kart {{ background: white; border: 1px solid {RENK['cizgi']}; border-radius: 20px; padding: 1.2rem 1.4rem;
         box-shadow: 0 1px 2px rgba(20,27,52,0.04), 0 8px 24px rgba(20,27,52,0.05); }}
.kart-acik {{ background: white; border: 1px dashed #CDD1E3; border-radius: 20px; padding: 1.3rem 1.4rem; color: #3D4460; line-height: 1.6; }}
.bolum-baslik {{ font-size: 1.25rem; font-weight: 800; color: {RENK['lacivert']}; margin: 1.6rem 0 0.7rem 0; }}
.karar {{ border-radius: 22px; padding: 1.5rem 1.6rem; box-shadow: 0 10px 30px rgba(20,27,52,0.07); }}
.karar-ust {{ display: flex; align-items: center; gap: 0.75rem; }}
.karar-nokta {{ width: 14px; height: 14px; border-radius: 50%; }}
.karar-etiket {{ font-size: 2.2rem; font-weight: 800; letter-spacing: -0.01em; line-height: 1.05; }}
.karar-yuzde {{ margin-left: auto; font-family: 'JetBrains Mono', monospace; font-size: 2rem; font-weight: 600; }}
.karar-alt {{ color: #3D4460; margin-top: 0.5rem; font-size: 0.97rem; }}
.olcek {{ height: 10px; border-radius: 6px; margin-top: 1.1rem; position: relative;
          background: linear-gradient(90deg, {RENK['degil']} 0%, {RENK['degil']} 28%, {RENK['olabilir']} 32%,
          {RENK['olabilir']} 68%, {RENK['spam']} 72%, {RENK['spam']} 100%); }}
.olcek-imlec {{ position: absolute; top: -6px; width: 22px; height: 22px; margin-left: -11px; border-radius: 50%;
                background: white; border: 4px solid {RENK['lacivert']}; box-shadow: 0 2px 6px rgba(0,0,0,0.25); }}
.olcek-yazi {{ display: flex; justify-content: space-between; font-size: 0.76rem; color: {RENK['gri']}; margin-top: 0.45rem; }}
.mini {{ display: inline-block; border-radius: 999px; padding: 0.2rem 0.7rem; font-size: 0.8rem; font-weight: 600;
         margin: 0 0.35rem 0.4rem 0; background: white; border: 1px solid {RENK['cizgi']}; color: #3D4460; }}
.kelime {{ border-radius: 7px; padding: 0.08rem 0.3rem; margin: 0 0.04rem; }}
.metin-kutu {{ font-size: 1.05rem; line-height: 2.1; }}
.istat {{ background: white; border: 1px solid {RENK['cizgi']}; border-radius: 18px; padding: 0.95rem 1.1rem; margin-bottom: 0.8rem;
          box-shadow: 0 6px 18px rgba(20,27,52,0.04); }}
.istat-sayi {{ font-family: 'JetBrains Mono', monospace; font-size: 1.75rem; font-weight: 600; line-height: 1.15; }}
.istat-yazi {{ font-size: 0.84rem; color: {RENK['gri']}; margin-top: 0.15rem; line-height: 1.35; }}
.aciklama {{ font-size: 0.86rem; color: {RENK['gri']}; }}
.lejant span {{ display: inline-flex; align-items: center; gap: 6px; margin-right: 14px; font-size: 0.85rem; color: #3D4460; }}
.lejant i {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; }}

/* Telefon */
.telefon {{ width: 100%; max-width: 345px; box-sizing: border-box; height: 670px; margin: 0 auto; border-radius: 50px;
            background: linear-gradient(160deg, #2A3050, #10142A); padding: 12px;
            box-shadow: 0 30px 60px rgba(20,27,52,0.28), inset 0 0 0 2px rgba(255,255,255,0.08); }}
.ekran {{ width: 100%; height: 100%; border-radius: 40px; background: #F3F4F9; overflow: hidden; display: flex; flex-direction: column; }}
.durum-cubugu {{ display: flex; justify-content: space-between; padding: 12px 26px 4px 26px; font-size: 0.78rem; font-weight: 700; color: #111827; }}
.centik {{ width: 96px; height: 26px; background: #0B0E1E; border-radius: 999px; margin: 10px auto -26px auto; }}
.uygulama-baslik {{ padding: 8px 18px 12px 18px; background: #F3F4F9; }}
.uygulama-baslik b {{ font-size: 1.5rem; color: #111827; letter-spacing: -0.02em; }}
.sayaclar {{ font-size: 0.74rem; color: {RENK['gri']}; margin-top: 4px; display: flex; gap: 10px; }}
.liste {{ flex: 1; overflow-y: auto; padding: 4px 12px 12px 12px; }}
.mesaj {{ display: flex; gap: 10px; background: white; border-radius: 18px; padding: 10px 12px; margin-bottom: 9px;
          box-shadow: 0 1px 3px rgba(20,27,52,0.06); }}
.mesaj.yeni {{ animation: gel 0.6s cubic-bezier(.2,.8,.2,1); }}
@keyframes gel {{ from {{ opacity: 0; transform: translateY(-14px) scale(0.98); }} to {{ opacity: 1; transform: none; }} }}
.avatar {{ flex: 0 0 34px; height: 34px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
           font-size: 0.72rem; font-weight: 800; color: white; }}
.mesaj-govde {{ flex: 1; min-width: 0; }}
.mesaj-ust {{ display: flex; justify-content: space-between; font-size: 0.7rem; color: {RENK['gri']}; font-weight: 600; }}
.mesaj-metin {{ font-size: 0.82rem; color: #1F2437; margin: 3px 0 7px 0; line-height: 1.35; overflow-wrap: anywhere; }}
.mesaj-alt {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
.rozet {{ border-radius: 999px; padding: 2px 9px; font-size: 0.64rem; font-weight: 800; letter-spacing: 0.02em; }}
.neden {{ font-size: 0.66rem; color: {RENK['gri']}; }}
.bos {{ text-align: center; color: {RENK['gri']}; margin-top: 50%; font-size: 0.9rem; padding: 0 24px; line-height: 1.5; }}

/* Karışıklık tablosu */
.karisiklik {{ border-collapse: separate; border-spacing: 6px; width: 100%; font-size: 0.92rem; }}
.karisiklik, .karisiklik tr {{ border: none !important; background: transparent !important; }}
.karisiklik td, .karisiklik th {{ padding: 0.7rem 0.8rem; text-align: center; border-radius: 12px; border: none !important; }}
.karisiklik th {{ font-weight: 700; color: #3D4460; background: transparent; }}
.karisiklik td b {{ font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; }}
</style>
"""


def hero(baslik, alt, cipler):
    """Sayfanın üstündeki koyu başlık bandı. cipler: [(yazı, renk)]"""
    c = "".join(f'<span class="hero-cip"><i style="background:{r}"></i>{html.escape(y)}</span>' for y, r in cipler)
    return (f'<div class="hero"><div class="hero-ust">BIL 4129 · DOĞAL DİL İŞLEMEYE GİRİŞ</div>'
            f'<h1>{baslik}</h1><p>{alt}</p><div class="hero-cipler">{c}</div></div>')


def karar_karti(karar, olasilik, spam_diyen, toplam, dil_adi):
    renk = RENK[karar]
    yuzde = max(0.0, min(100.0, olasilik * 100))
    return f"""
<div class="karar" style="background:{ARKA[karar]}; border: 1px solid {renk}40;">
  <div class="karar-ust"><div class="karar-nokta" style="background:{renk}; box-shadow:0 0 0 6px {renk}26"></div>
    <div class="karar-etiket" style="color:{KOYU[karar]}">{ETIKET[karar]}</div>
    <div class="karar-yuzde" style="color:{KOYU[karar]}">%{yuzde:.0f}</div></div>
  <div class="karar-alt"><b>{toplam} modelin ortalaması</b> &nbsp;·&nbsp; tek tek bakıldığında <b>{spam_diyen}/{toplam}</b> model spam dedi &nbsp;·&nbsp; {dil_adi}</div>
  <div class="olcek"><div class="olcek-imlec" style="left: {yuzde:.1f}%"></div></div>
  <div class="olcek-yazi"><span>Spam değil</span><span>%30</span><span>Spam olabilir</span><span>%70</span><span>Spam</span></div>
</div>"""


def istat(sayi, yazi, renk=None):
    renk = renk or RENK["lacivert"]
    return f'<div class="istat"><div class="istat-sayi" style="color:{renk}">{sayi}</div><div class="istat-yazi">{yazi}</div></div>'


def rozet(karar, metin):
    return f'<span class="rozet" style="background:{ARKA[karar]}; color:{KOYU[karar]}; border:1px solid {RENK[karar]}55">{metin}</span>'


def telefon(mesajlar, saat, baslik_alt, bos_yazi):
    """mesajlar: en yenisi başta; her biri dict(gonderen, saat, metin, karar, olas, neden, yeni)."""
    sayac = {k: sum(m["karar"] == k for m in mesajlar) for k in ("spam", "olabilir", "degil")}
    if mesajlar:
        ogeler = []
        for m in mesajlar:
            renk = RENK[m["karar"]]
            neden = f'<span class="neden">neden: {html.escape(m["neden"])}</span>' if m.get("neden") else ""
            bas = m["gonderen"][-2:]
            ogeler.append(f"""
<div class="mesaj{' yeni' if m.get('yeni') else ''}">
  <div class="avatar" style="background:{renk}">{html.escape(bas)}</div>
  <div class="mesaj-govde">
    <div class="mesaj-ust"><span>{html.escape(m['gonderen'])}</span><span>{m['saat']}</span></div>
    <div class="mesaj-metin">{html.escape(m['metin'])}</div>
    <div class="mesaj-alt">{rozet(m['karar'], f"{ETIKET[m['karar']]} · %{m['olas'] * 100:.0f}")}{neden}</div>
  </div>
</div>""")
        icerik = "".join(ogeler)
    else:
        icerik = f'<div class="bos">{bos_yazi}</div>'
    return f"""
<div class="telefon"><div class="ekran">
  <div class="centik"></div>
  <div class="durum-cubugu"><span>{saat}</span><span>5G &nbsp;▮▮▮▯</span></div>
  <div class="uygulama-baslik"><b>Mesajlar</b>
    <div class="sayaclar"><span>{baslik_alt}</span><span style="color:{KOYU['spam']}">● {sayac['spam']} spam</span>
    <span style="color:{KOYU['olabilir']}">● {sayac['olabilir']} olabilir</span>
    <span style="color:{KOYU['degil']}">● {sayac['degil']} normal</span></div>
  </div>
  <div class="liste">{icerik}</div>
</div></div>"""
