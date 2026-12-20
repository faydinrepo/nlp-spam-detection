# Spam Detection – İstenmeyen Mesaj Tespiti

> **Canlı Demo (Streamlit):** [https://nlp-spam-detection-dogaldilisleme.streamlit.app](https://nlp-spam-detection-dogaldilisleme.streamlit.app)  
> Yerelde çalıştırmak için: `streamlit run app.py`

**BIL 4129 – Doğal Dil İşlemeye Giriş** dönem projesi.

Geleneksel makine öğrenmesi (`BoW / TF-IDF + Naive Bayes, Logistic Regression, Linear SVM`) ile Transformer modellerini (`DistilBERT`, `BERT`) SMS ve e-posta spam tespitinde karşılaştırıyoruz. Ana soru: **Modeller eğitimde hiç görmedikleri spam türlerinde ve başka bir alanda (`SMS → Enron e-posta`) ne kadar başarı kaybediyor, ve bu kayıp nasıl giderilir?**

## Proje Ekibi

- Burak YILMAZ
- Caner MUTLU
- Faruk DEMIR
- Furkan AYDIN
- Mustafa ÖZMEN

## Klasör Yapısı

```
01_veri_inceleme.ipynb               Hafta 6  – veri setleri, spam türlerinin gruplanması, kural belirsizliği
02_on_isleme.ipynb                   Hafta 7  – temizleme, bölmeler, eşleştirilmiş görülmeyen tür senaryoları, Enron havuzu
03_geleneksel_modeller.ipynb         Hafta 8  – BoW / TF-IDF + NB, LR, SVM (güven aralıklarıyla)
04_transformer_modeller.ipynb        Hafta 9  – DistilBERT ve BERT ince ayarı (GPU)
05_gorulmeyen_ve_cross_dataset.ipynb Hafta 10 – görülmeyen tür, SMS → Enron, alan uyarlama
06_karsilastirmali_analiz.ipynb      Hafta 11 – birleşik karşılaştırma, kısa yol analizi, hata ve hız/maliyet
07_turkce_spam.ipynb                 Ek       – Türkçe SMS spam (opsiyonel veri)
calistir.py                          Tüm notebook'ları sırayla çalıştırır
yardimci.py                          Ortak fonksiyonlar (veri, temizleme, modeller, metrikler)
transformer_yardimci.py              Transformer eğitim / tahmin fonksiyonları
app.py                               Streamlit canlı demo (mesaj analizi + telefon simülasyonu)
arayuz_stil.py                       Demo arayüzünün görsel bileşenleri
demo/uretilmis_mesajlar.csv          Simülasyon için yazılmış, veri setlerinde olmayan mesajlar
Proje_Raporu.docx                    Final proje raporu (Word)
Spam_Detection_Final_Sunum.pptx      Final sunum
data/raw/                            Ham veri (ilk notebook otomatik indirir)
data/processed/                      Notebook'ların ürettiği ara dosyalar
figures/  results/  models/          Grafikler, sonuç tabloları, kaydedilen modeller
results/arsiv_ilk_calistirma/        İlk sürümün (düzeltmelerden önceki) sonuçları
```

## Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**GPU (Transformer deneyleri için):** `pip install -r requirements.txt` CPU sürümlü PyTorch kurabilir. NVIDIA ekran kartlı (ör. RTX 3050) bir bilgisayarda CUDA'lı sürümü kurun:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # True ... çıkmalı
```

## Çalıştırma

Tüm deneyler tek komutla (notebook'lar çıktılarıyla birlikte güncellenir):

```bash
python calistir.py
```

- RTX 3050 Ti dizüstü bilgisayarda bütün çalıştırma yaklaşık 1 saat sürdü (çoğu Transformer eğitimleri). Geleneksel modellerin hepsi birkaç dakikada biter.
- GPU yoksa `04` atlanır, `05` ve `06` yalnızca geleneksel modellerle çalışır.
- Belirli notebook'lar: `python calistir.py 05 06`
- Notebook'ları elle de sırayla (`01 → 07`) çalıştırabilirsiniz. `data/raw` içinde veri yoksa ilk notebook otomatik indirir.

### Opsiyonel veriler

| Dosya (`data/raw/` içine) | Kaynak | Kullanıldığı yer |
|---|---|---|
| `TurkishSMSCollection.csv` | Turkish SMS Collection (Karasoy & Ballı, 2021; 4.751 SMS). `calistir.py` bunu [Hugging Face'teki kopyasından](https://huggingface.co/spaces/NimaKL/spamd/blob/main/TurkishSMSCollection.csv) **otomatik indirmeyi dener**; olmazsa elle indirip koyun. | `07_turkce_spam.ipynb`, demoda Türkçe modeller |
| `Dataset_5971.csv` | [Mendeley Data – SMS Phishing Dataset](https://data.mendeley.com/datasets/f45bkkt8pr/1) (Mishra & Soni, 2022) | `05` – eğitimde olmayan gerçek smishing mesajlarıyla görülmeyen tür testi |

Dosyalar yoksa ilgili bölümler otomatik atlanır; geri kalan her şey çalışır.

### Canlı Demo

```bash
streamlit run app.py
```

Demo, girilen metnin dilini algılar. İngilizce metinlerde SMS modellerini, Türkçe metinlerde (Türkçe veri/modeller varsa) Türkçe modelleri kullanır; Türkçe model yoksa İngilizce modellerin Türkçede güvenilir olmadığını belirten bir uyarı gösterir.

## Ana Bulgular

| Test | Sonuç |
|---|---|
| Standart SMS testi | Klasik (F1 0.909–0.942; LR/SVM 0.936–0.942) ve Transformer (0.932–0.947) aynı; %95 güven aralıkları örtüşüyor |
| Görülmeyen spam türü | Kayıp küçük: DistilBERT 0, BERT 1.2, klasik 2.5–5.0, Naive Bayes 7.5 puan recall |
| Kısa yol analizi | Numara/para/link silinince recall 7–30 puan düşüyor (bütün modeller) |
| SMS → Enron e-posta | Bütün modeller şans düzeyinde (ROC-AUC 0.45–0.58) |
| Alan uyarlama | +200 e-posta: Enron F1 klasik 0.77–0.87, Transformer 0.90–0.92 |
| Maliyet (CPU) | Transformer'lar 287–2.389 kat yavaş, 500–1.600 kat büyük |
| Türkçe | İngilizce modeller ipuçları silinince Türkçe spam'in %0'ını (NB %7.7) yakalıyor; Türkçe eğitimle F1 ≈ 0.97–1.00 |

Ayrıntılar: [Proje_Raporu.docx](Proje_Raporu.docx)

## Veri Setleri

- **SMS Spam Collection** – Almeida, Gómez Hidalgo & Yamakami (2011), UCI Machine Learning Repository
- **Enron-Spam** – Metsis, Androutsopoulos & Paliouras (2006), CSV hali: `github.com/MWiechmann/enron_spam_data`
- *(opsiyonel)* **Turkish SMS Collection** – Karasoy & Ballı (2021)
- *(opsiyonel)* **SMS Phishing Dataset** – Mishra & Soni (2022)

## Durum

- [x] Hafta 6 – Literatür, veri seçimi, spam türleri
- [x] Hafta 7 – Ön işleme ve test senaryoları
- [x] Hafta 8 – Geleneksel modeller
- [x] Hafta 9 – BERT / DistilBERT
- [x] Hafta 10 – Görülmeyen spam, cross-dataset ve alan uyarlama testleri
- [x] Hafta 11 – Analiz (karşılaştırma, kısa yol, hata, hız ve maliyet)
- [x] Hafta 12 – Final rapor, final sunum, Streamlit demo ve kod teslimi
