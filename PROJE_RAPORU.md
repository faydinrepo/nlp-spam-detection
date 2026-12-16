# İstenmeyen Mesaj Tespiti (Spam Detection): Geleneksel Makine Öğrenmesi ve Transformer Modellerinin Genelleme, Görülmeyen Tür ve Maliyet Karşılaştırması

**Ders:** BIL 4129 – Doğal Dil İşlemeye Giriş  
**Proje Ekibi:** Burak YILMAZ, Caner MUTLU, Faruk DEMIR, Furkan AYDIN, Mustafa ÖZMEN  
**Canlı Demo:** [https://nlp-spam-detection-dogaldilisleme.streamlit.app](https://nlp-spam-detection-dogaldilisleme.streamlit.app) ([app.py](app.py) — yerelde `streamlit run app.py`)

---

## 1. Özet

Bu çalışmada SMS ve e-posta mesajlarındaki istenmeyen içeriklerin (spam) tespitinde **geleneksel makine öğrenmesi** yaklaşımları (BoW ve TF-IDF tabanlı Multinomial Naive Bayes, Logistic Regression, Linear SVM) ile önceden eğitilmiş **Transformer** modelleri (**DistilBERT** ve **BERT**) sistematik biçimde karşılaştırılmıştır. Projede yalnızca standart test kümesi başarısına odaklanılmamış; asıl araştırma sorusu olarak modellerin **eğitimde hiç görmedikleri spam türlerinde (leave-one-type-out)** ve **alan dışı veri setinde (`SMS → Enron e-posta`, cross-dataset)** ne kadar performans kaybettiği ölçülmüştür.

Standart SMS test kümesinde (`776` mesaj, `98` spam) iki yaklaşım birbirine çok yakın sonuçlar vermiştir: en iyi geleneksel model olan **TF-IDF karakter + Logistic Regression** `F1 = 0.9479` elde ederken **DistilBERT** `F1 = 0.9462` (Precision `1.0000`, ROC-AUC `0.9965`) ve **BERT** `F1 = 0.9430` (Recall `0.9286`, ROC-AUC `0.9875`) değerlerine ulaşmıştır. Dört görülmeyen spam senaryosunda tüm modeller `0.9187–0.9637` aralığında ortalama F1 korumuş; ancak en belirgin kayıp klasik `Naive Bayes` modelinde özellikle `arkadaslik_sohbet` senaryosunda (`F1 = 0.8166`, bazala göre `-0.0925`) gözlenmiştir. En keskin ayrışma ise `SMS → Enron` (`4.000` dengeli e-posta) cross-dataset testinde ortaya çıkmıştır: **BERT** `F1 = 0.5582` ve `Recall = 0.7265` (`-%40.8` F1 düşüşü) ile alan kaymasına karşı açık ara en dirençli model olurken, `TF-IDF karakter + LR` `0.4974` (`-%47.5`), `DistilBERT` `0.4219` (`-%55.4`) ve `Naive Bayes` `0.2195` (`-%75.9`, `Recall = 0.1385`) düzeyinde kalmıştır. Buna karşın geleneksel modeller eğitimde **~126–1429 kat**, çıkarımda **~8.6–79 kat** daha hızlıdır ve `< 0.5 MB` disk alanı kaplar. Çalışma ayrıca tüm modellerin gerçek zamanlı olarak karşılaştırılabildiği bir **Streamlit** demo uygulamasıyla tamamlanmıştır.

---

## 2. Giriş ve Araştırma Sorusu

İstenmeyen mesajlar (spam), reklam ve abonelik tuzaklarından kimlik avı (phishing) ve dolandırıcılığa kadar uzanan ciddi bir güvenlik ve kullanıcı deneyimi sorunudur. Geleneksel makine öğrenmesi yöntemleri, sabit kelime veya karakter n-gram istatistiklerine dayandığı için bilinen kalıplarda çok yüksek doğruluk ve düşük maliyet sunar; ancak saldırganların kelime dağarcığını değiştirmesi, yazım bozması (obfuscation) uygulaması veya tamamen yeni bir spam temasına geçmesi durumunda kırılganlaşabilir.

Bu projenin temel araştırma sorusu şudur:

> **SMS spam verisi üzerinde eğitilen geleneksel makine öğrenmesi modelleri (BoW/TF-IDF + NB, LR, SVM) ile ince ayardan geçirilmiş Transformer modelleri (DistilBERT, BERT), eğitimde hiç görmedikleri spam türleriyle ve farklı bir metin alanıyla (e-posta) karşılaştıklarında başarıları ne kadar düşmektedir?**

Bu soruyu yanıtlamak için 6–12. haftalar boyunca veri keşfi, ön işleme, klasik modelleme, Transformer fine-tuning, leave-one-type-out görülmeyen tür deneyleri, `SMS → Enron` cross-dataset değerlendirmesi, hata/hız/maliyet analizi ve etkileşimli bir demo uygulaması aşamalı olarak geliştirilmiştir.

---

## 3. Literatür Taraması

SMS ve e-posta spam tespiti, Doğal Dil İşleme ve bilgi güvenliği literatüründe uzun süredir çalışılan bir ikili sınıflandırma problemidir:

- **Klasik Veri Setleri ve Temel Modeller:** Almeida, Gómez Hidalgo ve Yamakami (2011), kamuya açık **SMS Spam Collection** veri setini tanıtmış ve Token/TF-IDF temsilleriyle **SVM**'in SMS spam tespitinde yüksek doğruluk sağladığını göstermiştir. E-posta tarafında Metsis, Androutsopoulos ve Paliouras (2006), **Enron-Spam** veri seti üzerinde farklı **Naive Bayes** varyantlarını karşılaştırarak kelime sıklığına dayalı olasılıksal sınıflandırıcıların güçlü bir başlangıç çizgisi (baseline) oluşturduğunu ortaya koymuştur.
- **SMS ve E-posta Dilinin Farklılığı:** Delany, Buckley ve Greene (2012), SMS mesajlarının e-postalara kıyasla çok daha kısa, kısaltmalarla (`u`, `ur`, `txt`, `2day`) dolu ve konu/gövde yapısından yoksun olduğunu vurgulamıştır. Crawford vd. (2015) ise metin sınıflandırmada sınıf dengesizliği ve karakter/kelime n-gram seçimlerinin model genellemesini doğrudan etkilediğini raporlamıştır.
- **Bağlamsal Temsiller ve Transformer Mimarileri:** Vaswani vd. (2017) tarafından önerilen self-attention tabanlı Transformer mimarisi üzerine inşa edilen **BERT** (Devlin vd., 2019), çift yönlü bağlam temsili ve alt-kelime (WordPiece) parçalama sayesinde görünmeyen veya yazımı değiştirilmiş kelimelere karşı dayanıklılık sunar. Sanh vd. (2019) tarafından geliştirilen **DistilBERT**, bilgi damıtma (knowledge distillation) ile BERT parametrelerinin yaklaşık %40'ını azaltarak daha düşük gecikme ve donanım maliyetiyle yakın başarım hedeflemektedir.
- **Alan Kayması (Domain Shift) ve Sıfır-Gün Spam:** Mevcut literatürde modellerin çoğunlukla aynı dağılımdan rastgele ayrılmış test kümelerinde (%97–99 doğruluk) değerlendirilmesi, yeni spam türleri ve kanallar arası geçişlerdeki gerçek performans kaybını gizleyebilmektedir. Bu çalışma, klasik ve Transformer modellerini aynı deney düzeneğinde hem **tür dışarıda bırakma (leave-one-type-out)** hem **SMS → Enron cross-dataset** senaryolarında yan yana ölçerek bu boşluğu hedeflemektedir.

---

## 4. Veri Setleri, Spam Türleri ve Ön İşleme

### 4.1. Veri Setleri

| Veri Seti | Ham Kayıt | Tekil Kayıt | Ham / Spam Dağılımı | Ort./Medyan Uzunluk | Kullanım Amacı |
|---|---:|---:|---|---|---|
| **SMS Spam Collection** (Almeida vd., 2011) | 5.572 | 5.169 (temizlik sonrası 5.167) | 4.514 ham (%87.37) / 653 spam (%12.63) | Ham ~70.9 krk / Spam ~137.7 krk | Ana eğitim, doğrulama, standart test ve görülmeyen tür senaryoları |
| **Enron-Spam** (Metsis vd., 2006) | 33.716 | 30.494 | 15.910 ham / 14.584 spam | Ham medyan 790 krk / Spam medyan 649.5 krk | Cross-dataset test (`4.000` dengeli örneklem: `2.000` ham + `2.000` spam) |

### 4.2. Spam Türlerinin Gruplandırılması

Proje önerisinde yeni spam türlerine örnek olarak *phishing* ve *sahte kargo mesajları* anılmıştır; ancak 2011 tarihli UCI SMS Spam Collection veri seti spam alt türü etiketi içermemektedir ve ağırlıklı olarak mobil operatör kampanyaları, ödül çekilişleri, sohbet hatları ve zil sesi aboneliklerinden oluşmaktadır. Bu nedenle gerçekçi bir deney tasarımı kurabilmek amacıyla `yardimci.py` içinde düzenli ifade (regex) tabanlı 4 ana spam grubu tanımlanmıştır:

| Spam Türü | Örnek Anahtar Kelimeler | Mesaj Sayısı | Oran |
|---|---|---:|---:|
| `odul_cekilis` | `won`, `win`, `prize`, `claim`, `cash`, `draw`, `award` | 241 | %36.9 |
| `kampanya_reklam` | `offer`, `upgrade`, `camera`, `nokia`, `discount`, `free` | 114 | %17.5 |
| `arkadaslik_sohbet` | `chat`, `date`, `singles`, `sexy`, `lonely`, `meet` | 96 | %14.7 |
| `abonelik_icerik` | `ringtone`, `tones`, `subscription`, `club`, `polyphonic` | 85 | %13.0 |
| `diger` | Kurallara uymayan mesajlar (fıkra, karışık reklamlar vb.) | 117 | %17.9 |

Kural tabanlı etiketleme sırasında bir mesaj birden fazla desene uyarsa tanımlanan sıraya göre ilk eşleşen tür atanmaktadır; bu tasarım bir sınırlılık olarak raporun 10. bölümünde ele alınmıştır.

### 4.3. Ön İşleme, Veri Bölme ve Senaryo Tasarımı

- **Geleneksel modeller için ön işleme (`metin_temizle`):** Küçük harfe çevirme, HTML karakter temizliği (`&lt;`, `&gt;`, `&amp;`), e-posta/URL/para/telefon/sayı ifadelerinin silinmek yerine bilgi koruyucu özel tokenlara (`emailtoken`, `urltoken`, `paratoken`, `teltoken`, `sayitoken`) dönüştürülmesi, yaygın SMS kısaltmalarının açılması (`u → you`, `ur → your`, `r → are`, `2day → today`, `txt → text`, `msg → message`, `pls/plz → please`) ve noktalama/fazla boşluk temizliği. Boş kalan 2 ham mesaj çıkarılmıştır (`5.167` mesaj).
- **Transformer modelleri için girdi:** `DistilBERT` ve `BERT` kendi WordPiece tokenizer'ları ve bağlamsal yapıları nedeniyle **ham `text` sütunu** ile beslenmiştir.
- **Stratified Bölme:** `5.167` SMS mesajı hem sınıf (`ham`/`spam`) hem `spam_turu` bazında tabakalı (stratified, `RANDOM_STATE=42`) biçimde **%70 eğitim (`3.616`: `3.159` ham, `457` spam)**, **%15 doğrulama (`775`: `677` ham, `98` spam)** ve **%15 test (`776`: `678` ham, `98` spam)** olarak ayrılmıştır.
- **Görülmeyen Spam Senaryoları (`senaryolar.json`):** 4 ana türün her biri sırayla eğitim ve doğrulamadan tamamen çıkarılmıştır (`odul_cekilis`, `arkadaslik_sohbet`, `abonelik_icerik`, `kampanya_reklam`). Test kümesi, standart testteki `678` ham mesaj ile çıkarılan türe ait tüm spam mesajlarından (`85–241` adet) oluşmuştur. Tüm senaryolarda `train`/`val` içinde hedef türün sıfır adet bulunduğu `assert` kontrolleriyle doğrulanmıştır.

---

## 5. Yöntem ve Deney Düzeneği

### 5.1. Geleneksel Modeller (`03_geleneksel_modeller.ipynb`)

Üç metin temsili (**BoW** unigram, **TF-IDF kelime** 1–2 gram `sublinear_tf=True`, **TF-IDF karakter** `char_wb` 2–5 gram `sublinear_tf=True`; tümünde `min_df=2`) ile üç sınıflandırıcı (**Multinomial Naive Bayes**, **Logistic Regression** `class_weight="balanced"`, **Linear SVM / LinearSVC** `class_weight="balanced"`) eşleştirilerek 9 kombinasyon oluşturulmuştur. Hiperparametreler (`NB alpha ∈ {0.01, 0.05, 0.1, 0.5, 1.0}`, `LR C ∈ {0.1, 1, 10, 100}`, `SVM C ∈ {0.01, 0.1, 1, 10}`) doğrulama kümesinde `val_f1` skoruna göre seçilmiştir.

### 5.2. Transformer Modelleri (`04_transformer_modeller.ipynb`)

`distilbert-base-uncased` (`66.96M` parametre) ve `bert-base-uncased` (`109.48M` parametre) modelleri `AutoModelForSequenceClassification` (`num_labels=2`) ile **NVIDIA GeForce RTX 5060 Laptop GPU** üzerinde `fp16` karma hassasiyet, `max_length = 128`, `batch_size = 16`, `AdamW` (`weight_decay = 0.01`), lineer ısınma (`warmup = 0.1`) ve gradyan kırpma (`max_norm = 1.0`) kullanılarak fine-tune edilmiştir. Doğrulama kümesinde `lr ∈ {2e-5, 3e-5, 5e-5}` ve `epoch ∈ {2, 3, 4}` (toplam 18 deneme) taranmıştır:

- **DistilBERT en iyi ayar:** `lr = 5e-5`, `epoch = 4` (`val_f1 = 0.9794`, `val_roc_auc = 0.9975`)
- **BERT en iyi ayar:** `lr = 2e-5`, `epoch = 4` (`val_f1 = 0.9845`, `val_roc_auc = 0.9959`)

---

## 6. Deneysel Sonuçlar

### 6.1. Standart SMS Test Kümesi Sonuçları (`776` mesaj, `98` spam)

| Model | Yaklaşım | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| **TF-IDF karakter + Logistic Regression** (`C=10`) | Geleneksel | **0.9871** | 0.9681 | **0.9286** | **0.9479** | 0.9787 |
| **TF-IDF kelime + Logistic Regression** (`C=10`) | Geleneksel | **0.9871** | 0.9889 | 0.9082 | 0.9468 | 0.9788 |
| **TF-IDF kelime + Linear SVM** (`C=1`) | Geleneksel | **0.9871** | 0.9889 | 0.9082 | 0.9468 | 0.9777 |
| **DistilBERT** (`lr=5e-5, ep=4`) | Transformer | **0.9871** | **1.0000** | 0.8980 | 0.9462 | **0.9965** |
| **BERT** (`lr=2e-5, ep=4`) | Transformer | 0.9858 | 0.9579 | **0.9286** | 0.9430 | 0.9875 |
| **TF-IDF kelime + Naive Bayes** (`alpha=0.05`) | Geleneksel | 0.9781 | 0.9551 | 0.8673 | 0.9091 | 0.9667 |

Standart testte veri seti dengesizliği (`%87.4` ham) nedeniyle doğruluk tüm modellerde `%97.8–98.7` bandındadır. F1 skorunda geleneksel modeller ile Transformer'lar neredeyse eşittir; buna karşın **DistilBERT** sıfır yanlış alarm (`Precision = 1.0000`) ve en yüksek `ROC-AUC` (`0.9965`) değerine ulaşmıştır. Spam türlerine göre recall incelendiğinde, `arkadaslik_sohbet` grubunda DistilBERT ve BERT `1.000` (14/14) recall alırken klasik modeller `0.786–0.929` aralığında kalmıştır; `diger` grubunda ise BERT `0.722` (13/18), klasik modeller `0.667` (12/18), DistilBERT `0.611` (11/18) recall elde etmiştir.

![Geleneksel ve Transformer Karşılaştırması](figures/hafta9_transformer_sonuclari.png)

### 6.2. Görülmeyen Spam Senaryoları (Leave-One-Type-Out)

Aşağıdaki tabloda 4 görülmeyen spam senaryosundaki F1 skorları ve ortalama performanslar sunulmaktadır:

| Model | `odul_cekilis` F1 | `arkadaslik_sohbet` F1 | `abonelik_icerik` F1 | `kampanya_reklam` F1 | Görülmeyen Ort. F1 | Ort. Tür Recall Düşüşü |
|---|---:|---:|---:|---:|---:|---:|
| **BERT** | **0.9896** | **0.9514** | 0.9586 | 0.9554 | **0.9637** | +0.0161 |
| **DistilBERT** | 0.9876 | 0.9412 | 0.9581 | 0.9646 | 0.9629 | -0.0001 |
| **TF-IDF karakter + LR** | 0.9812 | 0.9468 | 0.9586 | 0.9600 | 0.9616 | +0.0154 |
| **TF-IDF kelime + LR** | 0.9748 | 0.9399 | 0.9576 | **0.9735** | 0.9614 | +0.0100 |
| **TF-IDF kelime + Linear SVM** | 0.9789 | 0.9282 | **0.9639** | 0.9593 | 0.9576 | +0.0210 |
| **TF-IDF kelime + Naive Bayes** | 0.9550 | 0.8166 | 0.9524 | 0.9507 | 0.9187 | +0.0043 |

- **Ana gözlem 1 (`arkadaslik_sohbet` kırılganlığı):** Kelime dağarcığı diğer spam türlerinden daha farklı olan `arkadaslik_sohbet` çıkarıldığında klasik **Naive Bayes** ciddi düşüş yaşamış (`F1 = 0.8166`, bazal SMS'e göre `-0.0925` / `%10.2` kayıp, `Recall = 0.7188`), **BERT** (`0.9514`) ise en yüksek F1'i korumuştur.
- **Ana gözlem 2 (Neden bazı F1 skorları bazalın üzerinde?):** Bazal SMS testinde `diger` grubu (`0.61–0.72` recall) yer alırken, leave-one-type-out test kümelerinde yalnızca hedeflenen türün spam'leri (`%11.1–%26.2` spam oranı) bulunmaktadır. Bu nedenle aynı türün görülen testteki recall değeriyle kıyaslama (`gorulen_tur_recall` vs. görülmeyen `recall`) daha adil bir ölçüttür: bu ölçütle `odul_cekilis` ve `arkadaslik_sohbet` senaryolarında modellerde `%2.5` ile `%8.5` arasında recall kaybı gözlenmiştir (`TF-IDF kelime + NB` `arkadaslik_sohbet` recall'unda `0.7857 → 0.7188`, `-%8.5`).

![Görülmeyen Spam Senaryoları F1](figures/hafta10_gorulmeyen_f1.png)

### 6.3. Cross-Dataset Testi (`SMS → Enron E-posta`, `4.000` mesaj)

| Model | Accuracy | Precision | Recall | Enron F1 | ROC-AUC | SMS F1 → Enron F1 Düşüşü | Yüzde Düşüş |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BERT** | 0.4250 | 0.4532 | **0.7265** | **0.5582** | 0.4350 | -0.3848 | **-%40.81** |
| **TF-IDF karakter + LR** | 0.4715 | 0.4742 | 0.5230 | 0.4974 | 0.4753 | -0.4505 | -%47.53 |
| **TF-IDF kelime + LR** | 0.4748 | 0.4711 | 0.4115 | 0.4393 | 0.4621 | -0.5075 | -%53.60 |
| **TF-IDF kelime + Linear SVM** | 0.5033 | 0.5044 | 0.3735 | 0.4292 | 0.4783 | -0.5176 | -%54.67 |
| **DistilBERT** | 0.4808 | 0.4758 | 0.3790 | 0.4219 | 0.4387 | -0.5243 | -%55.41 |
| **TF-IDF kelime + Naive Bayes** | **0.5075** | **0.5286** | 0.1385 | 0.2195 | **0.5710** | -0.6896 | -%75.86 |

Alan dışı (`SMS → E-posta`) geçişinde tüm modeller `%40.8` ile `%75.9` arasında F1 kaybetmiştir. **BERT**, geniş ön-eğitim temsili sayesinde e-posta spamlerinin **%72.65**'ini yakalayarak en yüksek F1'i (`0.5582`) korumuştur. Klasik tarafta **TF-IDF karakter + LR** (`0.4974`), kelime tabanlı klasik modelleri ve hatta **DistilBERT**'i (`0.4219`) geride bırakmıştır; buna karşılık `Naive Bayes` SMS'te öğrendiği yüksek olasılıklı kısa kelimeleri uzun e-postalarda bulamadığı için `0.1385` recall'da çökmüştür.

![Standart, Görülmeyen ve Cross-Dataset Karşılaştırma](figures/hafta11_genel_karsilastirma.png)

---

## 7. Hata Analizi

Hafta 11 kapsamında en iyi geleneksel model (`TF-IDF karakter + LR`) ile `DistilBERT` ve `BERT` modellerinin hem SMS test (`776` mesaj) hem Enron (`4.000` mesaj) hataları (`results/hafta11_hatali_tahminler.csv`, `3.261` kayıt) incelenmiştir:

| Model | SMS FP | SMS FN | Enron FP | Enron FN |
|---|---:|---:|---:|---:|
| **BERT** | 4 | 7 | 1.753 | **547** |
| **TF-IDF karakter + LR** | 3 | 7 | 1.160 | 954 |
| **TF-IDF kelime + LR** | 1 | 9 | 924 | 1.177 |
| **TF-IDF kelime + Linear SVM** | 1 | 9 | 734 | 1.253 |
| **DistilBERT** | **0** | 10 | 835 | 1.242 |
| **TF-IDF kelime + Naive Bayes** | 4 | 13 | **247** | 1.723 |

- **SMS Test Hata Örüntüleri:**
  - `TF-IDF karakter + LR` ve `BERT`'in **ikisinin de kaçırdığı 6 spam mesajının** 4'ü `diger` grubundaki fıkra/espri biçiminde yazılmış mesajlardır (ör. *"Did you hear about the new 'Divorce Barbie'? It comes with all of Ken's stuff!"*, *"Do you realize that in about 40 years..."*); çünkü bu mesajlar tipik reklam/çağrı token'ı taşımamaktadır.
  - Klasik modelin kaçırıp BERT'in yakaladığı `diger` örneğinde (*"Email AlertFrom: Jeri StewartSize: 2KBSubject: Low-cost prescripiton drvgsTo listen to email call 123"*) yazım bozma (`prescripiton drvgs`) karakter/kelime modelini yanıltırken BERT alt-kelime bağlamıyla spam'i yakalamıştır.
- **Enron Hata Örüntüleri:**
  - Enron'da e-postaların SMS'e göre ~10 kat uzun olması ve farklı sözdizimi taşıması nedeniyle `BERT` klasik modele kıyasla **541 spam e-postasını ekstra yakalamıştır** (`FN_klasik_TP_bert = 541`); ancak SMS'teki kısa ham mesaj dağılımına alışkın olduğu için uzun kurumsal e-postaların bir kısmını yanlışlıkla spam işaretlemiştir (`FP = 1.753`, `TN_klasik_FP_bert = 623`).

![SMS ve Enron Hata Dağılımları](figures/hafta11_hata_dagilimi.png)

---

## 8. Hız, Bellek ve Maliyet Karşılaştırması

| Model | Donanım | Eğitim Süresi (sn) | Çıkarım (ms / 1000 mesaj) | Disk Boyutu (MB) | Özellik / Parametre | SMS F1 | Enron F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **TF-IDF kelime + Naive Bayes** | CPU | **0.055** | **12.61** | 0.46 | 8.834 özellik | 0.9091 | 0.2195 |
| **TF-IDF kelime + Logistic Regression** | CPU | 0.069 | 13.50 | **0.25** | 8.834 özellik | 0.9468 | 0.4393 |
| **TF-IDF kelime + Linear SVM** | CPU | 0.062 | 15.90 | **0.25** | 8.834 özellik | 0.9468 | 0.4292 |
| **TF-IDF karakter + Logistic Regression** | CPU | 0.343 | 61.45 | 0.49 | 19.502 özellik | **0.9479** | 0.4974 |
| **DistilBERT** | RTX 5060 GPU | 43.413 | 527.18 | 256.10 | 66.955.010 param | 0.9462 | 0.4219 |
| **BERT** | RTX 5060 GPU | 78.160 | 996.24 | 418.35 | 109.483.778 param | 0.9430 | **0.5582** |

- Geleneksel modeller eğitimde **~126–1429 kat**, çıkarımda **~8.6–79 kat** daha hızlıdır ve `< 0.5 MB` yer kaplar.
- **Pratik Mimari Önerisi:** Gerçek üretim sistemlerinde, yüksek güvenli mesajları `< 0.06 ms/mesaj` gecikmeyle CPU'da eleyen **TF-IDF karakter + Logistic Regression** ön filtresi ile yalnızca sınırda kalan belirsiz mesajları veya alan dışı yeni kampanyaları inceleyen **BERT** ikinci aşama doğrulayıcısını birleştiren **hibrit (iki kademeli) mimari**, hem maliyet hem genelleme açısından en verimli çözümdür.

![Hız ve Bellek Maliyeti Ödünleşimi](figures/hafta11_hiz_maliyet_f1.png)

---

## 9. Canlı Demo Uygulaması (`app.py`)

Projedeki tüm modelleri etkileşimli biçimde test edebilmek için **Streamlit** tabanlı [app.py](file:///c:/Users/Furkan/Desktop/Ödevler%20ve%20Bitirme/nlp-spam-detection/app.py) geliştirilmiştir:

- **Canlı Tahmin & Karşılaştırma Sekmesi:** Kullanıcı hazır örnek butonlarını (Ham SMS, Ödül/Çekiliş, Arkadaşlık, Abonelik, Görülmeyen Phishing/Sahte Kargo, Enron E-posta) seçebilir veya kendi metnini girerek **Analiz Et** butonuna basabilir. Uygulama ön işlenmiş metni (`metin_temizle`), kural tabanlı tür eşleşmesini (`spam_turu_bul`) ve yüklü modellerin (`TF-IDF karakter + LR`, `TF-IDF kelime + LR`, `TF-IDF kelime + Linear SVM`, `TF-IDF kelime + NB`, `DistilBERT`, `BERT`) tahminlerini, spam olasılıklarını (`%`) ve milisaniye cinsinden sürelerini tablo + bar grafik olarak sunar.
- **Deneysel Sonuçlar Sekmesi:** Hafta 11 birleşik karşılaştırma ve hız/maliyet tabloları ile ana grafikleri gösterir.
- **Yerel ve Bulut Uyumluluğu:** Yerel ortamda `models/*.joblib` ve `models/*_best/` ağırlıklarını kullanır; `.gitignore` nedeniyle ağırlıkların bulunmadığı bulut ortamlarında (ör. Streamlit Community Cloud) klasik modelleri `sms_hazir.csv` veya `sms_yukle()` üzerinden bellekte otomatik eğitir, Transformer modelleri için ise opsiyonel `DISTILBERT_REPO` / `BERT_REPO` ortam değişkenlerini destekler.
- **Yerel Çalıştırma:** `streamlit run app.py`

---

## 10. Sınırlılıklar ve Gelecek Çalışmalar

1. **Kural tabanlı tür etiketleme:** SMS veri setinde spam alt türü etiketleri bulunmadığından 4 tür regex kurallarıyla türetilmiştir; bu durum bazı mesajların `diger` grubuna düşmesine veya birden fazla gruba uyanların ilk kurala atanmasına yol açmaktadır. Gelecekte LLM veya insan doğrulamalı alt tür etiketlemesi yapılabilir.
2. **Sınırlı bağlam uzunluğu (`max_length = 128`):** SMS'ler için fazlasıyla yeterli olan `128` token sınırı, medyan ~650–790 karakter olan Enron e-postalarının son bölümlerini kesebilmektedir; cross-dataset testlerinde `max_length = 256/512` ve e-posta eşik kalibrasyonu (threshold tuning) eklenebilir.
3. **Tek yönlü Cross-Dataset:** Deneyler `SMS → Enron` yönünde kurulmuştur; `Enron → SMS` ve modern phishing/kargo veri setleriyle çift yönlü değerlendirme genelleme bulgularını güçlendirecektir.

---

## 11. Sonuç

Bu çalışma, aynı alandaki standart SMS spam tespitinde **TF-IDF karakter n-gram + Logistic Regression** gibi hafif bir geleneksel modelin Transformer'larla aynı F1 düzeyine (`0.9479` vs `0.9462/0.9430`) yüzlerce kat daha düşük maliyetle ulaşabildiğini göstermiştir. Buna karşılık eğitimde görülmeyen türlerde ve özellikle **alan dışı geçişte (`SMS → Enron`)** **BERT**, bağlamsal temsili sayesinde `Recall = 0.7265` ve `F1 = 0.5582` ile en yüksek dayanıklılığı sergilemiştir. Elde edilen bulgular, maliyet ve genelleme dengesini gözeten hibrit spam tespit sistemlerinin tasarımına doğrudan ışık tutmaktadır.

---

## 12. Kaynakça

- Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering (DocEng)*, 259–262.
- Crawford, M., Khoshgoftaar, T. M., Prusa, J. D., Richter, A. N., & Al Najada, H. (2015). Survey of review spam detection using machine learning techniques. *Journal of Big Data*, 2(1), 23.
- Delany, S. J., Buckley, M., & Greene, D. (2012). SMS spam filtering: Methods and data. *Expert Systems with Applications*, 39(10), 9899–9908.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*, 4171–4186.
- Metsis, V., Androutsopoulos, I., & Paliouras, G. (2006). Spam filtering with Naive Bayes – Which Naive Bayes? *Proceedings of the 3rd Conference on Email and Anti-Spam (CEAS)*.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *NeurIPS Workshop on Energy Efficient Machine Learning and Cognitive Computing*.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
