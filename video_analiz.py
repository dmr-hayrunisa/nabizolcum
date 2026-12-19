"""Kaydedilmiş bir videodan (veya canlı demoda kaydedilmiş iz .csv dosyasından) nabız ölçer.

Kullanım:
    python video_analiz.py video.mp4
    python video_analiz.py kayitlar/normal_1.csv --referans 74

Çıktılar sonuclar/<dosya_adi>/ klasörüne yazılır:
    iz.csv, sinyal.png, spektrum.png, bpm_zaman.png, ozet.txt
"""
import argparse
import os

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rppg.analiz import IzToplayici, csv_oku, nabiz_sinyali, bpm_hesapla, bpm_zaman_serisi, FS
from rppg.sinyal import bpm_tahmin
from rppg.yontemler import YONTEMLER
from rppg.yuz import BOLGELER


def videodan_iz(yol, sabit_roi=None, goster=False):
    cap = cv2.VideoCapture(yol)
    if not cap.isOpened():
        raise IOError(f"Video açılamadı: {yol}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    top = IzToplayici(sabit_roi=sabit_roi)
    i = 0
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        top.ekle(kare, i / fps)
        i += 1
        if goster:
            for kutu in top.son_roi.values():
                cv2.rectangle(kare, kutu[:2], kutu[2:], (0, 255, 0), 2)
            cv2.imshow("analiz", kare)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if goster:
        cv2.destroyAllWindows()
    gecerli = len(top.zaman)
    print(f"{i} kare okundu, {gecerli} karede yüz bulundu ({100 * gecerli / max(i, 1):.0f}%).")
    return top


def iz_yukle(yol, sabit_roi=None, goster=False, onbellek=None):
    """Video veya .csv iz dosyasından (zaman, {bolge: rgb}) döndürür."""
    if yol.lower().endswith(".csv"):
        return csv_oku(yol)
    if onbellek and os.path.exists(onbellek):
        return csv_oku(onbellek)
    top = videodan_iz(yol, sabit_roi, goster)
    if onbellek:
        top.csv_kaydet(onbellek)
    return np.array(top.zaman), {b: np.array(top.iz[b]) for b in top.iz}


def analiz_et(yol, referans=None, goster=False):
    ad = os.path.splitext(os.path.basename(yol))[0]
    klasor = os.path.join("sonuclar", ad)
    os.makedirs(klasor, exist_ok=True)
    t, iz = iz_yukle(yol, goster=goster,
                     onbellek=None if yol.endswith(".csv") else os.path.join(klasor, "iz.csv"))
    if len(t) < FS * 5:
        print("Yeterli veri yok (en az 5 sn yüz görünmeli).")
        return
    satirlar = []
    sonuc = {}
    print(f"\n{'Bölge':10s} " + " ".join(f"{y:>8s}" for y in YONTEMLER))
    for b in BOLGELER + ("hepsi",):
        degerler = []
        for y in YONTEMLER:
            bpm, snr = bpm_hesapla(t, iz[b], y)
            sonuc[(b, y)] = (bpm, snr)
            degerler.append(f"{bpm:8.1f}")
        satir = f"{b:10s} " + " ".join(degerler)
        print(satir)
        satirlar.append(satir)
    if referans:
        print(f"Referans: {referans:.1f} BPM")

    # --- Grafikler ---
    fig, eksen = plt.subplots(len(YONTEMLER), 1, figsize=(10, 7), sharex=True)
    for ax, y in zip(eksen, YONTEMLER):
        tt, s = nabiz_sinyali(t, iz["hepsi"], y)
        ax.plot(tt - tt[0], s, lw=1)
        ax.set_ylabel(y)
        ax.grid(alpha=0.3)
    eksen[-1].set_xlabel("Zaman (s)")
    fig.suptitle("Filtrelenmiş nabız sinyalleri")
    fig.tight_layout()
    fig.savefig(os.path.join(klasor, "sinyal.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for y in YONTEMLER:
        _, s = nabiz_sinyali(t, iz["hepsi"], y)
        bpm, _, f, p = bpm_tahmin(s, FS)
        m = (f >= 0.5) & (f <= 3.5)
        ax.plot(f[m] * 60, p[m] / p[m].max(), label=f"{y} ({bpm:.0f} BPM)")
    if referans:
        ax.axvline(referans, color="k", ls="--", label=f"Referans ({referans:.0f})")
    ax.set_xlabel("Nabız (BPM)")
    ax.set_ylabel("Normalize güç")
    ax.set_title("Güç spektrumu")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(klasor, "spektrum.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for y in YONTEMLER:
        zt, bpm, _ = bpm_zaman_serisi(t, iz["hepsi"], y)
        ax.plot(zt - t[0], bpm, marker=".", label=y)
    if referans:
        ax.axhline(referans, color="k", ls="--", label="Referans")
    ax.set_xlabel("Zaman (s)")
    ax.set_ylabel("BPM")
    ax.set_title("10 sn kayan pencere ile nabız")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(klasor, "bpm_zaman.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(klasor, "ozet.txt"), "w", encoding="utf-8") as f:
        f.write(f"Dosya: {yol}\nSüre: {t[-1] - t[0]:.1f} s\n")
        if referans:
            f.write(f"Referans: {referans:.1f} BPM\n")
        f.write(f"\n{'Bölge':10s} " + " ".join(f"{y:>8s}" for y in YONTEMLER) + "\n")
        f.write("\n".join(satirlar) + "\n")
    print(f"Grafikler ve özet: {klasor}/")
    return sonuc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Videodan temassız nabız ölçümü")
    ap.add_argument("dosya", help="video (.mp4/.avi/.mov) veya iz dosyası (.csv)")
    ap.add_argument("--referans", type=float, help="akıllı saat / oksimetre değeri (BPM)")
    ap.add_argument("--goster", action="store_true", help="işlerken videoyu göster")
    a = ap.parse_args()
    analiz_et(a.dosya, a.referans, a.goster)
