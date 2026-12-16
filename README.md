# Spam Detection – İstenmeyen Mesaj Tespiti

> **Canlı Demo (Streamlit):** [https://nlp-spam-detection-dogaldilisleme.streamlit.app](https://nlp-spam-detection-dogaldilisleme.streamlit.app)  
> Yerelde çalıştırmak için: `streamlit run app.py`

**BIL 4129 – Doğal Dil İşlemeye Giriş** dönem projesi.

Geleneksel makine öğrenmesi (`BoW / TF-IDF + Naive Bayes, Logistic Regression, Linear SVM`) ile Transformer modellerinin (`DistilBERT`, `BERT`) SMS ve e-posta spam tespitindeki başarısını karşılaştırıyoruz. Ana soru: **modeller eğitimde hiç görmedikleri spam türlerinde ve alan dışı veri setinde (`SMS → Enron`) ne kadar başarı kaybediyor?**

## Proje Ekibi

- Burak YILMAZ
- Caner MUTLU
- Faruk DEMIR
- Furkan AYDIN
- Mustafa ÖZMEN

## Klasör Yapısı

```
01_veri_inceleme.ipynb               Hafta 6 – veri setleri, spam türlerinin gruplanması
02_on_isleme.ipynb                   Hafta 7 – temizleme, bölmeler, görülmeyen spam senaryoları
03_geleneksel_modeller.ipynb         Hafta 8 – BoW / TF-IDF + Naive Bayes, LR, SVM
04_transformer_modeller.ipynb        Hafta 9 – DistilBERT ve BERT ince ayarı
05_gorulmeyen_ve_cross_dataset.ipynb Hafta 10 – görülmeyen spam ve cross-dataset testleri
06_karsilastirmali_analiz.ipynb      Hafta 11 – karşılaştırma, hata ve hız/maliyet analizi
app.py                               Streamlit canlı demo uygulaması
PROJE_RAPORU.md                      Final proje raporu (literatür, sonuçlar, analiz, kaynakça)
Spam_Detection_Final_Sunum.pptx      Final sunum slaytları (25 slayt, anlatıcı dağılımlı)
yardimci.py                          Ortak fonksiyonlar (temizleme, spam türü kuralları, veri yükleme)
data/raw/                            Ham veri (SMS Spam Collection, Enron-Spam)
data/processed/                      Notebook'ların ürettiği ara dosyalar
figures/  results/  models/          Grafikler, sonuç tabloları, kaydedilen modeller
```

## Çalıştırma

```bash
pip install -r requirements.txt
jupyter notebook
```

Notebook'lar sırayla (`01 → 02 → 03 → 04 → 05 → 06`) çalıştırılmalıdır. `data/raw` içinde veri yoksa ilk notebook otomatik indirir.

### Canlı Demo'yu Çalıştırma

```bash
streamlit run app.py
```

## Veri Setleri

- **SMS Spam Collection** – Almeida, Gómez Hidalgo & Yamakami (2011), UCI Machine Learning Repository
- **Enron-Spam** – Metsis, Androutsopoulos & Paliouras (2006), CSV hali: `github.com/MWiechmann/enron_spam_data`

## Durum

- [x] Hafta 6 – Literatür, veri seçimi, spam türleri
- [x] Hafta 7 – Ön işleme ve test senaryoları
- [x] Hafta 8 – Geleneksel modeller
- [x] Hafta 9 – BERT / DistilBERT
- [x] Hafta 10 – Görülmeyen spam ve cross-dataset testleri
- [x] Hafta 11 – Analiz (karşılaştırma, hata, hız ve maliyet)
- [x] Hafta 12 – Final rapor, final sunum, Streamlit demo ve kod teslimi
