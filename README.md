# Spam Detection – İstenmeyen Mesaj Tespiti

Doğal Dil İşleme dersi dönem projesi.

Geleneksel makine öğrenmesi (TF-IDF + NB / LR / SVM) ile Transformer modellerinin (BERT, DistilBERT) spam tespitindeki başarısını karşılaştırıyoruz. Ana soru: modeller eğitimde görmedikleri spam türlerinde ne kadar başarı kaybediyor?

## Klasör yapısı

```
01_veri_inceleme.ipynb        Hafta 6 – veri setleri, spam türlerinin gruplanması
02_on_isleme.ipynb            Hafta 7 – temizleme, bölmeler, görülmeyen spam senaryoları
03_geleneksel_modeller.ipynb  Hafta 8 – BoW / TF-IDF + Naive Bayes, LR, SVM
yardimci.py                   ortak fonksiyonlar (temizleme, spam türü kuralları, veri yükleme)
data/raw/                     ham veri (SMS Spam Collection, Enron-Spam)
data/processed/               notebook'ların ürettiği ara dosyalar
figures/  results/  models/   grafikler, sonuç tabloları, kaydedilen modeller
```

## Çalıştırma

```
pip install -r requirements.txt
jupyter notebook
```

Notebook'lar sırayla (01 → 02 → 03) çalıştırılmalı. `data/raw` içinde veri yoksa ilk notebook otomatik indirir.

## Veri setleri

- SMS Spam Collection – Almeida & Hidalgo, UCI Machine Learning Repository
- Enron-Spam – Metsis vd. (2006), CSV hali: github.com/MWiechmann/enron_spam_data

## Durum

- [x] Hafta 6 – Literatür, veri seçimi, spam türleri
- [x] Hafta 7 – Ön işleme ve test senaryoları
- [x] Hafta 8 – Geleneksel modeller
- [ ] Hafta 9 – BERT / DistilBERT
- [ ] Hafta 10 – Görülmeyen spam ve cross-dataset testleri
- [ ] Hafta 11 – Analiz
- [ ] Hafta 12 – Rapor ve sunum
