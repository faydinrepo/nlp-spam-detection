"""
Tüm deneyleri sırayla çalıştırır (notebook'lar çıktılarıyla birlikte yerinde güncellenir).

Kullanım:
    python calistir.py            # 01 -> 07, GPU varsa Transformer'lar dahil
    python calistir.py 05 06      # yalnızca belirtilen notebook'lar

- GPU (CUDA) yoksa 04 atlanır; 05 ve 06 yalnızca geleneksel modellerle çalışır.
- Türkçe veri (data/raw/TurkishSMSCollection.csv) yoksa indirilmeye çalışılır; indirilemezse 07 atlanır.
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ANA = Path(__file__).resolve().parent
NOTEBOOKLAR = [
    "01_veri_inceleme.ipynb",
    "02_on_isleme.ipynb",
    "03_geleneksel_modeller.ipynb",
    "04_transformer_modeller.ipynb",
    "05_gorulmeyen_ve_cross_dataset.ipynb",
    "06_karsilastirmali_analiz.ipynb",
    "07_turkce_spam.ipynb",
]


def ortam_kontrol():
    sys.path.insert(0, str(ANA))
    import transformer_yardimci as ty
    from yardimci import TURKCE_SMS_DOSYASI, turkce_sms_indir
    turkce_sms_indir()
    print("Python      :", sys.version.split()[0])
    print("PyTorch     :", "kurulu" if ty.TORCH_VAR else "KURULU DEĞİL")
    print("Cihaz       :", ty.cihaz_adi())
    print("Türkçe veri :", "var" if TURKCE_SMS_DOSYASI.exists() else "yok (07 atlanacak)")
    if ty.TORCH_VAR and not ty.cuda_var():
        print("\nUYARI: PyTorch CUDA'yı görmüyor. GPU'lu bilgisayarda README'deki CUDA'lı PyTorch kurulumunu yapın.")
    return ty.transformer_calisabilir(), TURKCE_SMS_DOSYASI.exists()


def calistir(ad):
    yol = ANA / ad
    nb = nbformat.read(yol, as_version=4)
    t0 = time.time()
    print(f"\n>>> {ad} çalışıyor ...", flush=True)
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ANA)}}).execute()
    nbformat.write(nb, yol)
    print(f"    tamam ({(time.time() - t0) / 60:.1f} dk)", flush=True)


def main():
    gpu, turkce = ortam_kontrol()
    secim = sys.argv[1:]
    liste = [n for n in NOTEBOOKLAR if not secim or n[:2] in secim]
    baslangic = time.time()
    for ad in liste:
        if ad.startswith("04") and not gpu:
            print(f"\n--- {ad} atlandı (GPU yok)")
            continue
        if ad.startswith("07") and not turkce:
            print(f"\n--- {ad} atlandı (Türkçe veri yok)")
            continue
        try:
            calistir(ad)
        except Exception as e:  # noqa: BLE001
            if ad.startswith("07"):
                print(f"    07 (opsiyonel Türkçe) hata verdi, atlanıyor: {str(e)[:300]}")
                continue
            raise
    print(f"\nHepsi bitti: {(time.time() - baslangic) / 60:.1f} dk. Sonuçlar results/ ve figures/ klasörlerinde.")


if __name__ == "__main__":
    main()
