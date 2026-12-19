"""Deney değerlendirmesi: tüm kayıtları referans nabız değerleriyle karşılaştırır.

etiketler.csv biçimi (ilk satır başlık):
    dosya,referans_bpm,kosul,kisi
    kayitlar/normal_1.csv,74,normal,kisi1
    kayitlar/los_isik_1.csv,71,los_isik,kisi1
    videolar/hareket_1.mp4,80,hareket,kisi2

Kullanım:  python degerlendir.py [etiketler.csv]

Çıktılar (sonuclar/ klasörü):
    tum_olcumler.csv      her kayıt x yöntem tahmini ve hata
    ozet_yontem.csv       yöntem bazında MAE, RMSE, Pearson r, ±5 BPM içinde kalma oranı
    ozet_kosul.csv        koşul x yöntem MAE tablosu
    ozet_bolge.csv        bölge (alın / yanaklar / hepsi) x yöntem MAE tablosu
    mae_kosul.png, dagilim.png, bland_altman.png, bolge_mae.png
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rppg.analiz import bpm_hesapla
from rppg.yontemler import YONTEMLER
from rppg.yuz import BOLGELER
from video_analiz import iz_yukle

CIKTI = "sonuclar"


def metrikler(tahmin, ref):
    tahmin, ref = np.asarray(tahmin, float), np.asarray(ref, float)
    m = np.isfinite(tahmin)
    hata = tahmin[m] - ref[m]
    r = np.corrcoef(tahmin[m], ref[m])[0, 1] if m.sum() > 2 else float("nan")
    return {
        "MAE": float(np.mean(np.abs(hata))) if len(hata) else float("nan"),
        "RMSE": float(np.sqrt(np.mean(hata ** 2))) if len(hata) else float("nan"),
        "r": float(r),
        "±5 BPM %": float(100 * np.mean(np.abs(hata) <= 5)) if len(hata) else float("nan"),
        "n": int(m.sum()),
    }


def main(etiket_yolu="etiketler.csv"):
    os.makedirs(CIKTI, exist_ok=True)
    os.makedirs(os.path.join(CIKTI, "iz_onbellek"), exist_ok=True)
    with open(etiket_yolu, encoding="utf-8-sig") as f:
        ham = list(csv.DictReader(f))
    # Tekrarlanan başlık satırlarını / hatalı satırları atla, aynı dosya iki kez varsa sonuncuyu kullan
    secili = {}
    for e in ham:
        try:
            float(e["referans_bpm"])
        except (TypeError, ValueError):
            continue
        secili[e["dosya"].strip()] = e
    etiketler = list(secili.values())
    satirlar = []
    for e in etiketler:
        yol = e["dosya"].strip()
        ref = float(e["referans_bpm"])
        kosul = e.get("kosul", "").strip() or "genel"
        kisi = e.get("kisi", "").strip()
        ad = os.path.splitext(os.path.basename(yol))[0]
        print(f"> {yol}  (ref {ref:.0f})")
        try:
            t, iz = iz_yukle(yol, onbellek=os.path.join(CIKTI, "iz_onbellek", ad + ".csv"))
        except Exception as hata:
            print("  ATLANDI:", hata)
            continue
        for b in BOLGELER + ("hepsi",):
            for y in YONTEMLER:
                bpm, snr = bpm_hesapla(t, iz[b], y)
                satirlar.append(dict(dosya=yol, kosul=kosul, kisi=kisi, bolge=b, yontem=y,
                                     referans=ref, tahmin=bpm, hata=bpm - ref, snr=snr))
        tah = {y: next(s["tahmin"] for s in satirlar[::-1] if s["dosya"] == yol and s["bolge"] == "hepsi" and s["yontem"] == y)
               for y in YONTEMLER}
        print("  " + "  ".join(f"{y}={v:.1f}" for y, v in tah.items()))

    if not satirlar:
        print("Değerlendirilecek kayıt yok.")
        return

    with open(os.path.join(CIKTI, "tum_olcumler.csv"), "w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        yaz.writeheader()
        for s in satirlar:
            yaz.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in s.items()})

    hepsi = [s for s in satirlar if s["bolge"] == "hepsi"]

    # --- Yöntem özeti ---
    print("\n=== Yöntem karşılaştırması (tüm yüz bölgeleri birlikte) ===")
    print(f"{'Yöntem':7s} {'MAE':>6s} {'RMSE':>6s} {'r':>6s} {'±5%':>6s} {'n':>4s}")
    ozet = {}
    with open(os.path.join(CIKTI, "ozet_yontem.csv"), "w", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        yaz.writerow(["yontem", "MAE", "RMSE", "r", "±5 BPM %", "n"])
        for y in YONTEMLER:
            s = [x for x in hepsi if x["yontem"] == y]
            m = metrikler([x["tahmin"] for x in s], [x["referans"] for x in s])
            ozet[y] = m
            yaz.writerow([y] + [f"{m[k]:.2f}" for k in ("MAE", "RMSE", "r", "±5 BPM %")] + [m["n"]])
            print(f"{y:7s} {m['MAE']:6.2f} {m['RMSE']:6.2f} {m['r']:6.2f} {m['±5 BPM %']:6.0f} {m['n']:4d}")

    # --- Koşul x yöntem ---
    kosullar = sorted({x["kosul"] for x in hepsi})
    tablo = np.full((len(kosullar), len(YONTEMLER)), np.nan)
    for i, k in enumerate(kosullar):
        for j, y in enumerate(YONTEMLER):
            s = [x for x in hepsi if x["kosul"] == k and x["yontem"] == y]
            tablo[i, j] = metrikler([x["tahmin"] for x in s], [x["referans"] for x in s])["MAE"]
    with open(os.path.join(CIKTI, "ozet_kosul.csv"), "w", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        yaz.writerow(["kosul"] + list(YONTEMLER))
        for i, k in enumerate(kosullar):
            yaz.writerow([k] + [f"{v:.2f}" for v in tablo[i]])
    print("\n=== Koşullara göre MAE (BPM) ===")
    print(f"{'Koşul':14s} " + " ".join(f"{y:>7s}" for y in YONTEMLER))
    for i, k in enumerate(kosullar):
        print(f"{k:14s} " + " ".join(f"{v:7.2f}" for v in tablo[i]))

    # --- Bölge x yöntem ---
    bolgeler = list(BOLGELER) + ["hepsi"]
    btablo = np.full((len(bolgeler), len(YONTEMLER)), np.nan)
    for i, b in enumerate(bolgeler):
        for j, y in enumerate(YONTEMLER):
            s = [x for x in satirlar if x["bolge"] == b and x["yontem"] == y]
            btablo[i, j] = metrikler([x["tahmin"] for x in s], [x["referans"] for x in s])["MAE"]
    with open(os.path.join(CIKTI, "ozet_bolge.csv"), "w", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        yaz.writerow(["bolge"] + list(YONTEMLER))
        for i, b in enumerate(bolgeler):
            yaz.writerow([b] + [f"{v:.2f}" for v in btablo[i]])
    print("\n=== Yüz bölgesine göre MAE (BPM) ===")
    for i, b in enumerate(bolgeler):
        print(f"{b:14s} " + " ".join(f"{v:7.2f}" for v in btablo[i]))

    # --- Grafikler ---
    renkler = {"GREEN": "#4c9a2a", "CHROM": "#d9822b", "POS": "#2b6cb0"}
    gen = 0.8 / len(YONTEMLER)
    for ad, tb, etiket, dosya in ((kosullar, tablo, "Koşul", "mae_kosul.png"),
                                  (bolgeler, btablo, "Yüz bölgesi", "bolge_mae.png")):
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(ad)), 4))
        x = np.arange(len(ad))
        for j, y in enumerate(YONTEMLER):
            ax.bar(x + (j - 1) * gen, tb[:, j], gen, label=y, color=renkler[y])
        ax.set_xticks(x)
        ax.set_xticklabels(ad)
        ax.set_xlabel(etiket)
        ax.set_ylabel("MAE (BPM)")
        ax.set_title(f"{etiket} bazında ortalama mutlak hata")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(CIKTI, dosya), dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    refs = [x["referans"] for x in hepsi]
    lo, hi = min(refs) - 15, max(refs) + 15
    for y in YONTEMLER:
        s = [x for x in hepsi if x["yontem"] == y]
        ax.scatter([x["referans"] for x in s], [x["tahmin"] for x in s], label=y, color=renkler[y], alpha=0.8)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="Doğru eşleşme")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Referans nabız (BPM)")
    ax.set_ylabel("Kameradan ölçülen nabız (BPM)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "dagilim.png"), dpi=150)
    plt.close(fig)

    en_iyi = min(ozet, key=lambda y: ozet[y]["MAE"])
    s = [x for x in hepsi if x["yontem"] == en_iyi and np.isfinite(x["tahmin"])]
    ort = np.array([(x["tahmin"] + x["referans"]) / 2 for x in s])
    fark = np.array([x["tahmin"] - x["referans"] for x in s])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(ort, fark, color=renkler[en_iyi])
    md, sd = fark.mean(), fark.std()
    ax.axhline(md, color="k", label=f"Ortalama fark {md:.1f}")
    ax.axhline(md + 1.96 * sd, color="r", ls="--", label=f"±1.96 SS ({md - 1.96 * sd:.1f}, {md + 1.96 * sd:.1f})")
    ax.axhline(md - 1.96 * sd, color="r", ls="--")
    ax.set_xlabel("Ortalama (BPM)")
    ax.set_ylabel("Fark: kamera - referans (BPM)")
    ax.set_title(f"Bland-Altman ({en_iyi})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "bland_altman.png"), dpi=150)
    plt.close(fig)
    print(f"\nTablolar ve grafikler '{CIKTI}/' klasörüne yazıldı. En iyi yöntem: {en_iyi}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "etiketler.csv")
