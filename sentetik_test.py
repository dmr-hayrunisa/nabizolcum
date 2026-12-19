"""Sentetik test: nabzı bilinen yapay bir "cilt" videosu üretip yöntemlerin doğru BPM bulup bulmadığını kontrol eder.

Gerçek veriye geçmeden önce kodun doğru çalıştığını gösterir (raporda 'doğrulama' bölümü olarak kullanılabilir).

Kullanım:  python sentetik_test.py
"""
import numpy as np

from rppg.analiz import IzToplayici, bpm_hesapla
from rppg.yontemler import YONTEMLER

rng = np.random.default_rng(42)
FPS = 30
SURE = 30  # saniye
H, W = 120, 160
ROI = {"alin": (40, 30, 120, 90)}
CILT = np.array([95.0, 130.0, 180.0])        # BGR ten rengi
NABIZ_YON = np.array([0.53, 0.77, 0.33])     # BGR: nabız en çok yeşilde görülür


def ppg_dalgasi(t, bpm):
    f = bpm / 60.0
    # Temel + harmonik: gerçek PPG dalga şekline benzer
    return np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t + 0.8)


def video_uret(bpm, isik_degisimi=0.0, gurultu=2.0, hareket=0.0):
    t = np.arange(SURE * FPS) / FPS
    nabiz = ppg_dalgasi(t, bpm) * 0.6               # ~0.6 gri seviye: gözle görünmez
    isik = 1 + isik_degisimi * np.sin(2 * np.pi * 0.25 * t) + 0.5 * isik_degisimi * np.sin(2 * np.pi * 1.7 * t + 1)
    kareler = []
    for i in range(len(t)):
        renk = (CILT + NABIZ_YON * nabiz[i]) * isik[i]
        kare = np.empty((H, W, 3), np.float32)
        kare[:] = renk
        if hareket > 0:  # hareket: kareye yavaşça değişen gölge
            golge = np.linspace(1 - hareket * np.sin(0.9 * t[i]), 1, W, dtype=np.float32)
            kare *= golge[None, :, None]
        kare += rng.normal(0, gurultu, kare.shape).astype(np.float32)
        kareler.append(np.clip(kare, 0, 255).astype(np.uint8))
    return t, kareler


def main():
    senaryolar = [
        ("Sabit ışık", dict()),
        ("Işık değişimi %3", dict(isik_degisimi=0.03)),
        ("Yüksek gürültü", dict(gurultu=8.0)),
        ("Işık + hareket", dict(isik_degisimi=0.02, hareket=0.03)),
    ]
    gercek_bpmler = [55, 72, 95, 130]
    print(f"{'Senaryo':22s} {'Gerçek':>6s} " + " ".join(f"{y:>7s}" for y in YONTEMLER))
    hatalar = {y: [] for y in YONTEMLER}
    for ad, ayar in senaryolar:
        for gb in gercek_bpmler:
            t, kareler = video_uret(gb, **ayar)
            top = IzToplayici(sabit_roi=ROI, maske_kullan=False)
            for ti, k in zip(t, kareler):
                top.ekle(k, ti)
            tz = np.array(top.zaman)
            rgb = np.array(top.iz["hepsi"])
            sonuc = []
            for y in YONTEMLER:
                bpm, _ = bpm_hesapla(tz, rgb, y)
                hatalar[y].append(abs(bpm - gb))
                sonuc.append(f"{bpm:7.1f}")
            print(f"{ad:22s} {gb:6d} " + " ".join(sonuc))
    print("\nOrtalama mutlak hata (MAE, BPM):")
    for y, h in hatalar.items():
        print(f"  {y:6s}: {np.mean(h):.2f}")


if __name__ == "__main__":
    main()
