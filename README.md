<div align="center">

# Spam Detection – İstenmeyen Mesaj Tespiti

**BIL 4129 – Doğal Dil İşlemeye Giriş · Dönem Projesi**

Geleneksel makine öğrenmesi (`BoW / TF-IDF + NB, LR, Linear SVM`) ile Transformer modellerinin (`DistilBERT`, `BERT`) SMS ve e-posta spam tespitinde görülmeyen spam türleri, alan değişimi (`SMS → Enron e-posta`), kısa yol bağımlılığı ve Türkçe SMS üzerindeki karşılaştırmalı analizi.

<br/>

[![Canlı Demo](https://img.shields.io/badge/Canl%C4%B1%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://nlp-spam-detection-dogaldilisleme.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Klasik%20ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](03_geleneksel_modeller.ipynb)
[![PyTorch](https://img.shields.io/badge/PyTorch-Transformers-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](04_transformer_modeller.ipynb)
[![Ders](https://img.shields.io/badge/BIL%204129-NLP-4C1?style=for-the-badge)](#-proje-ekibi)

<br/>

[Canlı Demo](#-canlı-demo) · [Ana Bulgular](#-ana-bulgular) · [Görsel Analiz](#-görsel-analiz) · [Deney Hattı](#-deney-hattı-ve-proje-yapısı) · [Kurulum](#-kurulum-ve-çalıştırma) · [Veri Setleri](#-veri-setleri) · [Ekip](#-proje-ekibi)

</div>

---

> [!IMPORTANT]
> **Ana Araştırma Sorusu:** Modeller eğitimde hiç görmedikleri spam türlerinde ve başka bir alanda (`SMS → Enron e-posta`) ne kadar başarı kaybediyor, ve bu kayıp nasıl giderilir?

## 🚀 Canlı Demo

Uygulamayı doğrudan tarayıcıda deneyebilir veya yerelde çalıştırabilirsiniz:

- **Çevrimiçi:** [nlp-spam-detection-dogaldilisleme.streamlit.app](https://nlp-spam-detection-dogaldilisleme.streamlit.app)
- **Yerelde:** `streamlit run app.py`

**Uygulama özellikleri:**
- **Mesaj Analizi:** Otomatik İngilizce / Türkçe dil algılama, karar kartı, *"neden spam?"* kelime ve ipucu açıklaması ile model olasılık kırılımı *(Türkçe veri/modeller yoksa İngilizce modellerin Türkçede güvenilir olmadığına dair uyarı gösterir)*.
- **Canlı Telefon Simülasyonu:** Veri setlerinde bulunmayan üretim mesajlarla ([`demo/uretilmis_mesajlar.csv`](demo/uretilmis_mesajlar.csv)) ayarlanabilir aralıkta anlık etiketleme ve sonunda başarı raporu.
- **Deneysel Sonuçlar:** Rapor kapsamındaki karşılaştırma tabloları ve etkileşimli grafikler.

---

## 📊 Ana Bulgular

![Üç testin büyük resmi: Standart SMS, Görülmeyen Tür ve Enron Alan Uyarlama](figures/hafta11_genel_karsilastirma.png)

### Özet Bulgular

| Test | Bulgu |
|---|---|
| **Standart SMS testi** | Klasik (`F1 0.909–0.942`; LR/SVM `0.936–0.942`) ve Transformer (`0.932–0.947`) aynı düzeyde; %95 güven aralıkları örtüşüyor. |
| **Görülmeyen spam türü** | Kayıp küçük: DistilBERT `0.0`, BERT `1.2`, klasik `2.5–5.0`, Naive Bayes `7.5` puan ortalama recall kaybı. |
| **Kısa yol analizi** | Numara/para/link silinince recall `7–30` puan düşüyor (tüm modellerde). |
| **SMS → Enron e-posta** | Tüm modeller şans düzeyinde (`ROC-AUC 0.45–0.58`). |
| **Alan uyarlama** | `+200` e-posta ile Enron F1: klasik `0.77–0.87`, Transformer `0.90–0.92` (`+1000` ile klasik `0.92–0.94`, Transformer `0.96`). |
| **Maliyet (CPU)** | Transformer'lar `287–2.389` kat yavaş, `500–1.600` kat büyük. |
| **Türkçe SMS** | İngilizce modeller ipuçları silinince Türkçe spam'in `%0`'ını (NB `%7.7`) yakalıyor; Türkçe eğitimle `F1 0.970–1.000`. |

### Model Bazlı Karşılaştırma

| Model | Tip | SMS F1 (%95 GA) | Görülmeyen Kayıp | Enron F1 (`0 → +200 → +1000`) | CPU (`ms/1K`) | Boyut |
|---|---|---:|---:|:---:|---:|---:|
| TF-IDF kelime + Naive Bayes | Geleneksel | `0.909` (0.862–0.952) | `-7.5 puan` | `0.184 → 0.774 → 0.922` | `14.8 ms` | `0.46 MB` |
| TF-IDF kelime + Logistic Regression | Geleneksel | `0.936` (0.897–0.969) | `-2.5 puan` | `0.437 → 0.842 → 0.918` | `15.5 ms` | `0.25 MB` |
| TF-IDF kelime + Linear SVM | Geleneksel | `0.941` (0.901–0.974) | `-5.0 puan` | `0.431 → 0.839 → 0.921` | `15.0 ms` | `0.25 MB` |
| TF-IDF karakter + Logistic Regression | Geleneksel | `0.942` (0.906–0.974) | `-3.7 puan` | `0.528 → 0.872 → 0.942` | `72.4 ms` | `0.49 MB` |
| **DistilBERT** | Transformer | **`0.947`** (0.911–0.979) | **`0.0 puan`** | `0.517 → 0.924 → 0.964` | `20.823 ms` | `256.1 MB` |
| BERT | Transformer | `0.932` (0.892–0.964) | `-1.2 puan` | `0.527 → 0.902 → 0.957` | `35.376 ms` | `418.3 MB` |

<sub>Ayrıntılı analiz ve yorumlar için [Proje_Raporu.docx](Proje_Raporu.docx) · [Spam_Detection_Final_Sunum.pptx](Spam_Detection_Final_Sunum.pptx)</sub>

---

## 📈 Görsel Analiz

<details>
<summary><b>⚡ Hız, Boyut ve F1 Dengesi (CPU)</b></summary>
<br/>

![CPU üzerinde hız vs. F1 başarısı ve model boyutu](figures/hafta11_hiz_maliyet_f1.png)

</details>

<details>
<summary><b>🔄 Alan Uyarlama Eğrisi (SMS → Enron)</b></summary>
<br/>

![Eğitime eklenen e-posta sayısına göre Enron ve SMS F1 değişimi](figures/hafta10_alan_uyarlama.png)

</details>

<details>
<summary><b>🧩 Kısa Yol (Shortcut) Analizi</b></summary>
<br/>

![Numara, para, link ve sayı ipuçları silindiğinde spam recall değişimi](figures/hafta11_kisa_yol.png)

</details>

<details>
<summary><b>🇹🇷 Türkçe SMS ve Çapraz Dil Bulguları</b></summary>
<br/>

![İngilizce vs. Türkçe eğitimli modellerin Türkçe SMS performansı](figures/turkce_sonuclar.png)

</details>

---

## 🧭 Deney Hattı ve Proje Yapısı

```mermaid
flowchart LR
    D["Veri Setleri (SMS, Enron, TR SMS, Smishing)"] --> P["01 Veri İnceleme & 02 Ön İşleme"]
    P --> C["03 Geleneksel Modeller (NB, LR, SVM)"]
    P --> T["04 Transformer (DistilBERT, BERT)"]
    C --> G["05 Görülmeyen Tür & Alan Uyarlama"]
    T --> G
    G --> A["06 Karşılaştırmalı Analiz & 07 Türkçe"]
    A --> App["app.py · Streamlit Canlı Demo"]
```

### Dosya ve Klasör Haritası

| Dosya / Klasör | Aşama | Açıklama |
|---|---|---|
| [`01_veri_inceleme.ipynb`](01_veri_inceleme.ipynb) | Hafta 6 | Veri setleri, spam türlerinin gruplanması, kural belirsizliği |
| [`02_on_isleme.ipynb`](02_on_isleme.ipynb) | Hafta 7 | Temizleme, bölmeler, eşleştirilmiş görülmeyen tür senaryoları, Enron havuzu |
| [`03_geleneksel_modeller.ipynb`](03_geleneksel_modeller.ipynb) | Hafta 8 | BoW / TF-IDF + NB, LR, Linear SVM (güven aralıklarıyla) |
| [`04_transformer_modeller.ipynb`](04_transformer_modeller.ipynb) | Hafta 9 | DistilBERT ve BERT ince ayarı (GPU) |
| [`05_gorulmeyen_ve_cross_dataset.ipynb`](05_gorulmeyen_ve_cross_dataset.ipynb) | Hafta 10 | Görülmeyen tür, `SMS → Enron` ve alan uyarlama |
| [`06_karsilastirmali_analiz.ipynb`](06_karsilastirmali_analiz.ipynb) | Hafta 11 | Birleşik karşılaştırma, kısa yol analizi, hata ve hız/maliyet |
| [`07_turkce_spam.ipynb`](07_turkce_spam.ipynb) | Ek | Türkçe SMS spam deneyleri (opsiyonel veri) |
| [`calistir.py`](calistir.py) | Araç | Tüm notebook'ları sırayla çalıştırır |
| [`yardimci.py`](yardimci.py) | Araç | Ortak fonksiyonlar (veri, temizleme, modeller, metrikler) |
| [`transformer_yardimci.py`](transformer_yardimci.py) | Araç | Transformer eğitim ve tahmin fonksiyonları |
| [`app.py`](app.py) | Demo | Streamlit canlı demo (mesaj analizi + telefon simülasyonu) |
| [`arayuz_stil.py`](arayuz_stil.py) | Demo | Demo arayüzünün görsel bileşenleri |
| [`demo/uretilmis_mesajlar.csv`](demo/uretilmis_mesajlar.csv) | Demo | Simülasyon için yazılmış, veri setlerinde olmayan mesajlar |
| [`Proje_Raporu.docx`](Proje_Raporu.docx) | Rapor | Final proje raporu (Word) |
| [`Spam_Detection_Final_Sunum.pptx`](Spam_Detection_Final_Sunum.pptx) | Sunum | Final sunum |
| `data/raw/` · `data/processed/` | Veri | Ham veri *(ilk notebook otomatik indirir)* ve işlenmiş ara dosyalar |
| `figures/` · `results/` · `models/` | Çıktı | Grafikler, sonuç tabloları ve kaydedilen modeller |
| `results/arsiv_ilk_calistirma/` | Arşiv | İlk sürümün (düzeltmelerden önceki) sonuçları |

---

## ⚙️ Kurulum ve Çalıştırma

### 1. Sanal ortam ve bağımlılıklar

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

> [!TIP]
> **GPU (Transformer deneyleri için):** `pip install -r requirements.txt` CPU sürümlü PyTorch kurabilir. NVIDIA ekran kartlı (ör. RTX 3050) bir bilgisayarda CUDA'lı sürümü kurup doğrulayın:
>
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall
> python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # True ... çıkmalı
> ```

### 2. Deneyleri çalıştırma

Tüm notebook'ları çıktılarıyla birlikte tek komutla güncellemek için:

```bash
python calistir.py
```

- RTX 3050 Ti dizüstü bilgisayarda tüm çalıştırma yaklaşık **1 saat** sürdü (çoğu Transformer eğitimleri). Geleneksel modellerin hepsi birkaç dakikada biter.
- GPU yoksa `04` atlanır; `05` ve `06` yalnızca geleneksel modellerle çalışır.
- Belirli notebook'ları çalıştırmak için: `python calistir.py 05 06`
- Notebook'ları elle de sırayla (`01 → 07`) çalıştırabilirsiniz. `data/raw/` içinde veri yoksa ilk notebook otomatik indirir.

### 3. Opsiyonel Veri Setleri

| Dosya (`data/raw/` içine) | Kaynak | Kullanıldığı Yer |
|---|---|---|
| `TurkishSMSCollection.csv` | Turkish SMS Collection (Karasoy & Ballı, 2021; 4.751 SMS). `calistir.py` bunu [Hugging Face'teki kopyasından](https://huggingface.co/spaces/NimaKL/spamd/blob/main/TurkishSMSCollection.csv) **otomatik indirmeyi dener**; olmazsa elle indirip koyun. | `07_turkce_spam.ipynb`, demoda Türkçe modeller |
| `Dataset_5971.csv` | [Mendeley Data – SMS Phishing Dataset](https://data.mendeley.com/datasets/f45bkkt8pr/1) (Mishra & Soni, 2022) | `05` – eğitimde olmayan gerçek smishing mesajlarıyla görülmeyen tür testi |

Dosyalar yoksa ilgili bölümler otomatik atlanır; geri kalan tüm deneyler normal çalışır.

---

## 📚 Veri Setleri

| Veri Seti | Kaynak / Atıf | Kullanım |
|---|---|---|
| **SMS Spam Collection** | Almeida, Gómez Hidalgo & Yamakami (2011), UCI Machine Learning Repository | Ana eğitim, test, görülmeyen tür ve kısa yol deneyleri |
| **Enron-Spam** | Metsis, Androutsopoulos & Paliouras (2006) — CSV: [MWiechmann/enron_spam_data](https://github.com/MWiechmann/enron_spam_data) | Alan dışı (`SMS → e-posta`) testi ve alan uyarlama |
| **Turkish SMS Collection** *(opsiyonel)* | Karasoy & Ballı (2021) | Türkçe SMS eğitimi ve çapraz dil testi |
| **SMS Phishing Dataset** *(opsiyonel)* | [Mishra & Soni (2022)](https://data.mendeley.com/datasets/f45bkkt8pr/1) | Gerçek smishing mesajlarıyla görülmeyen tür testi |

---

## ✅ Proje Durumu

- [x] **Hafta 6** – Literatür, veri seçimi, spam türleri
- [x] **Hafta 7** – Ön işleme ve test senaryoları
- [x] **Hafta 8** – Geleneksel modeller
- [x] **Hafta 9** – BERT / DistilBERT
- [x] **Hafta 10** – Görülmeyen spam, cross-dataset ve alan uyarlama testleri
- [x] **Hafta 11** – Analiz (karşılaştırma, kısa yol, hata, hız ve maliyet)
- [x] **Hafta 12** – Final rapor, final sunum, Streamlit demo ve kod teslimi

---

## 👥 Proje Ekibi

<div align="center">

**Burak YILMAZ** · **Caner MUTLU** · **Faruk DEMIR** · **Furkan AYDIN** · **Mustafa ÖZMEN**

</div>
