"""
Transformer (DistilBERT / BERT / Türkçe BERT) ince ayar ve tahmin fonksiyonları.

04, 05, 06 ve 07 notebook'ları aynı eğitim döngüsünü bu dosyadan kullanır.
- dinamik padding (her batch en uzun mesaja göre doldurulur -> SMS'lerde 3-4 kat hızlı)
- CUDA varsa fp16 karma hassasiyet, bellek yetmezse otomatik batch küçültme
- tekrarlanabilirlik için sabit seed
"""
import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    import torch
    from torch.optim import AdamW
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    from transformers import logging as hf_logging
    hf_logging.set_verbosity_error()
    TORCH_VAR = True
except ImportError:  # torch / transformers kurulu değil
    TORCH_VAR = False

from yardimci import RANDOM_STATE

MODEL_KIMLIKLERI = {
    "DistilBERT": "distilbert-base-uncased",
    "BERT": "bert-base-uncased",
}
KAYIT_KLASORU = {"DistilBERT": "distilbert_best", "BERT": "bert_best"}
MAX_LEN = 128
TRAIN_BS = 16
EVAL_BS = 64


def cuda_var():
    return TORCH_VAR and torch.cuda.is_available()


def cihaz():
    return torch.device("cuda" if cuda_var() else "cpu")


def cihaz_adi():
    if not TORCH_VAR:
        return "torch yok"
    if cuda_var():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return "cpu"


def transformer_calisabilir(cpu_izinli=False):
    """GPU varsa (veya CPU'da çalıştırmaya açıkça izin verildiyse) True."""
    if not TORCH_VAR:
        return False
    if cuda_var():
        return True
    return cpu_izinli or os.environ.get("SPAM_CPU_TRANSFORMER") == "1"


def model_kaynagi(model_id):
    """Test için model kimliklerini yerel klasörlere eşleme (SPAM_MODEL_HARITASI ortam değişkeni)."""
    harita = os.environ.get("SPAM_MODEL_HARITASI")
    if harita:
        return json.loads(harita).get(model_id, model_id)
    return model_id


def seed_ayarla(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bellek_temizle():
    gc.collect()
    if TORCH_VAR and torch.cuda.is_available():
        torch.cuda.empty_cache()


def model_yukle(kaynak, num_labels=2):
    kaynak = model_kaynagi(str(kaynak))
    yerel = Path(kaynak).exists()
    tok = AutoTokenizer.from_pretrained(kaynak, local_files_only=yerel)
    mod = AutoModelForSequenceClassification.from_pretrained(kaynak, num_labels=num_labels, local_files_only=yerel)
    return tok, mod


def _kodla(tok, metinler, max_len):
    enc = tok(list(map(str, metinler)), truncation=True, max_length=max_len)
    return enc["input_ids"], enc["attention_mask"]


def _batch_yap(ids, maskeler, indeksler, pad_id):
    uzunluk = max(len(ids[i]) for i in indeksler)
    girdi = torch.full((len(indeksler), uzunluk), pad_id, dtype=torch.long)
    maske = torch.zeros((len(indeksler), uzunluk), dtype=torch.long)
    for j, i in enumerate(indeksler):
        girdi[j, : len(ids[i])] = torch.tensor(ids[i])
        maske[j, : len(maskeler[i])] = torch.tensor(maskeler[i])
    return girdi, maske


def tahmin_olasilik(model, tok, metinler, batch_size=EVAL_BS, max_len=MAX_LEN, dev=None):
    """Spam olasılıklarını ve geçen süreyi (sn) döndürür. Mesajlar uzunluğa göre sıralanıp
    batch'lenir, sonuç orijinal sıraya geri konur."""
    dev = dev or cihaz()
    model.eval()
    model.to(dev)
    ids, maskeler = _kodla(tok, metinler, max_len)
    sira = np.argsort([len(x) for x in ids])
    olas = np.zeros(len(ids), dtype=float)
    use_amp = dev.type == "cuda"
    if use_amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for b in range(0, len(sira), batch_size):
            idx = sira[b: b + batch_size]
            girdi, maske = _batch_yap(ids, maskeler, idx, tok.pad_token_id or 0)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(input_ids=girdi.to(dev), attention_mask=maske.to(dev)).logits
            olas[idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    if use_amp:
        torch.cuda.synchronize()
    return olas, time.perf_counter() - t0


def _egit_ic(model, tok, tr_metin, tr_y, lr, epochs, batch_size, grad_accum, max_len,
             va_metin, va_y, eval_epochs, seed):
    dev = cihaz()
    model.to(dev)
    ids, maskeler = _kodla(tok, tr_metin, max_len)
    y = torch.tensor(np.asarray(tr_y), dtype=torch.long)
    rng = np.random.default_rng(seed)

    adim_epoch = int(np.ceil(len(ids) / batch_size / grad_accum))
    toplam = adim_epoch * epochs
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * toplam), toplam)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    gecmis = []
    for ep in range(1, epochs + 1):
        model.train()
        sira = rng.permutation(len(ids))
        opt.zero_grad()
        for adim, b in enumerate(range(0, len(sira), batch_size), start=1):
            idx = sira[b: b + batch_size]
            girdi, maske = _batch_yap(ids, maskeler, idx, tok.pad_token_id or 0)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = model(input_ids=girdi.to(dev), attention_mask=maske.to(dev),
                             labels=y[idx].to(dev)).loss / grad_accum
            scaler.scale(loss).backward()
            if adim % grad_accum == 0 or b + batch_size >= len(sira):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad()
        if va_metin is not None and (eval_epochs is None or ep in eval_epochs):
            from yardimci import metrikler
            p, _ = tahmin_olasilik(model, tok, va_metin, max_len=max_len)
            m = metrikler(np.asarray(va_y), (p >= 0.5).astype(int), p)
            m["epoch"] = ep
            gecmis.append(m)
    return gecmis


def egit(model_id, tr_metin, tr_y, lr=3e-5, epochs=3, va_metin=None, va_y=None, eval_epochs=None,
         batch_size=TRAIN_BS, grad_accum=1, max_len=MAX_LEN, seed=RANDOM_STATE):
    """Modeli ince ayardan geçirir. (model, tokenizer, doğrulama geçmişi, eğitim süresi sn) döndürür.
    GPU belleği yetmezse batch'i yarıya indirip gradyan biriktirmeyi ikiye katlayarak yeniden dener."""
    while True:
        seed_ayarla(seed)
        tok, model = model_yukle(model_id)
        t0 = time.perf_counter()
        try:
            gecmis = _egit_ic(model, tok, tr_metin, tr_y, lr, epochs, batch_size, grad_accum, max_len,
                              va_metin, va_y, eval_epochs, seed)
            return model, tok, gecmis, time.perf_counter() - t0
        except torch.cuda.OutOfMemoryError:
            if batch_size <= 2:
                raise
            del model
            bellek_temizle()
            batch_size, grad_accum = batch_size // 2, grad_accum * 2
            print(f"  GPU belleği yetmedi -> batch_size={batch_size}, grad_accum={grad_accum} ile tekrar deneniyor")


def kaydet(model, tok, klasor):
    klasor = Path(klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(klasor)
    tok.save_pretrained(klasor)


def klasor_boyutu_mb(yol):
    yol = Path(yol)
    return sum(f.stat().st_size for f in yol.rglob("*") if f.is_file()) / (1024 ** 2)


def parametre_sayisi(model):
    return int(sum(p.numel() for p in model.parameters()))
