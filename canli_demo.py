"""Canlı demo: laptop kamerasından gerçek zamanlı temassız nabız ölçümü.

Kullanım:
    python canli_demo.py                    # varsayılan kamera
    python canli_demo.py --kamera 1         # başka kamera
    python canli_demo.py --kosul normal     # 'k' ile yapılan kayıtların adı: normal_1.csv, normal_2.csv ...
    python canli_demo.py --video test.mp4   # kamera yerine video dosyası

Tuşlar:
    m : yöntem değiştir (POS -> CHROM -> GREEN)
    k : 30 saniyelik ölçüm kaydı başlat (kayitlar/ klasörüne iz .csv olarak kaydedilir)
    q / ESC : çıkış
"""
import argparse
import csv
import os
import time
from collections import deque

import numpy as np
import cv2

from rppg.analiz import IzToplayici, nabiz_sinyali, FS
from rppg.sinyal import bpm_tahmin
from rppg.yuz import BOLGELER

YONTEM_SIRASI = ["POS", "CHROM", "GREEN"]
RENKLER = {"alin": (0, 220, 255), "sol_yanak": (0, 255, 0), "sag_yanak": (255, 160, 0)}
PENCERE_S = 10.0   # BPM hesabında kullanılan son kaç saniye
MIN_S = 6.0        # ilk sonuç için gereken süre
KAYIT_S = 30.0     # 'k' ile yapılan kaydın süresi

# --- Türkçe karakterli yazı için PIL (yoksa ASCII'ye düşer) ---
try:
    from PIL import Image, ImageDraw, ImageFont
    _FONTLAR = {}

    def _font(boyut):
        if boyut not in _FONTLAR:
            for ad in ("arial.ttf", "DejaVuSans.ttf", "Arial.ttf",
                       "/System/Library/Fonts/Supplemental/Arial.ttf",
                       "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
                try:
                    _FONTLAR[boyut] = ImageFont.truetype(ad, boyut)
                    break
                except OSError:
                    continue
            else:
                _FONTLAR[boyut] = None
        return _FONTLAR[boyut]
except ImportError:
    Image = None

_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def yazilar_ciz(kare, yazilar):
    """yazilar: [(metin, (x, y), boyut, (B, G, R)), ...]"""
    if Image is not None and _font(20) is not None:
        img = Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        for metin, xy, boyut, renk in yazilar:
            d.text(xy, metin, font=_font(boyut), fill=(renk[2], renk[1], renk[0]))
        kare[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    else:
        for metin, (x, y), boyut, renk in yazilar:
            cv2.putText(kare, metin.translate(_ASCII), (x, y + boyut), cv2.FONT_HERSHEY_SIMPLEX,
                        boyut / 32.0, renk, 2, cv2.LINE_AA)


def sinyal_ciz(kare, s, x, y, w, h):
    cv2.rectangle(kare, (x, y), (x + w, y + h), (30, 30, 30), -1)
    if len(s) < 2:
        return
    s = np.asarray(s, float)
    s = (s - s.min()) / (np.ptp(s) + 1e-9)
    xs = np.linspace(x + 5, x + w - 5, len(s))
    ys = y + h - 5 - s * (h - 10)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    cv2.polylines(kare, [pts], False, (80, 80, 255), 2, cv2.LINE_AA)


def kayit_yaz(top, bas, yol):
    with open(yol, "w", newline="") as f:
        yaz = csv.writer(f)
        baslik = ["t"]
        for b in BOLGELER + ("hepsi",):
            baslik += [f"{b}_R", f"{b}_G", f"{b}_B"]
        yaz.writerow(baslik)
        for i in range(bas, len(top.zaman)):
            satir = [f"{top.zaman[i]:.4f}"]
            for b in BOLGELER + ("hepsi",):
                satir += [f"{v:.4f}" for v in top.iz[b][i]]
            yaz.writerow(satir)


def yeni_kayit_adi(kosul):
    os.makedirs("kayitlar", exist_ok=True)
    n = 1
    while os.path.exists(os.path.join("kayitlar", f"{kosul}_{n}.csv")):
        n += 1
    return os.path.join("kayitlar", f"{kosul}_{n}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--video", help="kamera yerine video dosyası")
    ap.add_argument("--dshow_kapali", action="store_true", help="Windows'ta DirectShow yerine varsayılan arka ucu kullan")
    ap.add_argument("--kosul", default="olcum", help="kayıt dosyalarının ön adı (ör. normal, los_isik, hareket)")
    a = ap.parse_args()

    def kamera_ac():
        # Windows'ta MSMF arka ucu bazı kameralarda kopuyor; DirectShow daha kararlı.
        if os.name == "nt" and not a.dshow_kapali:
            c = cv2.VideoCapture(a.kamera, cv2.CAP_DSHOW)
            if not c.isOpened():
                c = cv2.VideoCapture(a.kamera)
        else:
            c = cv2.VideoCapture(a.kamera)
        c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        c.set(cv2.CAP_PROP_FPS, 30)
        return c

    cap = cv2.VideoCapture(a.video) if a.video else kamera_ac()
    if not cap.isOpened():
        print("Kamera/video açılamadı.")
        return
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    top = IzToplayici()
    yontem_i = 0
    snr_gecmis = deque(maxlen=5)
    gecmis = deque(maxlen=5)    # gösterilen BPM'i yumuşatmak için son tahminler
    son_hesap = 0.0
    bpm_goster, snr_goster, sinyal = None, None, []
    kayit_bas, kayit_t0, kayit_yolu, son_mesaj, mesaj_t = None, None, None, "", 0.0
    kare_no = 0
    hata_sayisi = 0
    t_bas = time.perf_counter()
    fps_olcum = deque(maxlen=30)

    while True:
        ok, kare = cap.read()
        if not ok:
            if a.video:
                break
            # Kamera anlık kare veremediyse hemen kapanma: bekle, gerekirse yeniden aç
            hata_sayisi += 1
            if hata_sayisi % 30 == 0:
                print("Kameradan görüntü alınamıyor, yeniden açılıyor...")
                cap.release()
                time.sleep(1.0)
                cap = kamera_ac()
            if hata_sayisi > 300:
                print("Kamera yanıt vermiyor. Başka bir uygulama kamerayı kullanıyor olabilir.")
                break
            time.sleep(0.03)
            continue
        hata_sayisi = 0
        kare_no += 1
        t = kare_no / video_fps if a.video else time.perf_counter() - t_bas
        fps_olcum.append(time.perf_counter())
        yuz_var = top.ekle(kare, t)
        yontem = YONTEM_SIRASI[yontem_i]

        # Her 0.5 sn'de bir son 10 sn'den BPM hesapla
        if t - son_hesap >= 0.5:
            son_hesap = t
            tz, rgb = top.son_saniyeler(PENCERE_S)
            if len(tz) > 1 and tz[-1] - tz[0] >= MIN_S:
                tt, s = nabiz_sinyali(tz, rgb, yontem)
                bpm, snr, _, _ = bpm_tahmin(s, FS)
                if np.isfinite(bpm):
                    gecmis.append(bpm)
                    snr_gecmis.append(snr)
                    bpm_goster = float(np.median(gecmis))
                    snr_goster = float(np.median(snr_gecmis))
                sinyal = s[-int(FS * 5):]

        # --- Çizimler ---
        for ad, kutu in top.son_roi.items():
            cv2.rectangle(kare, kutu[:2], kutu[2:], RENKLER.get(ad, (255, 255, 255)), 2)
        h, w = kare.shape[:2]
        cv2.rectangle(kare, (0, 0), (w, 70), (20, 20, 20), -1)
        yazilar = []
        if not yuz_var:
            yazilar.append(("Yüz bulunamadı - kameraya bakın", (10, 20), 24, (0, 0, 255)))
            gecmis.clear()
            snr_gecmis.clear()
        elif bpm_goster is None:
            sure = top.zaman[-1] - top.zaman[0] if top.zaman else 0
            yazilar.append((f"Ölçülüyor... %{min(100, int(100 * sure / MIN_S))}", (10, 20), 24, (255, 255, 255)))
        else:
            # Eşikler gerçek kamera ölçümlerine göre: rPPG'de SNR tipik olarak -10..+5 dB arasıdır
            kalite, renk = ("iyi", (0, 220, 0)) if snr_goster > 0 else \
                           ("orta", (0, 200, 255)) if snr_goster > -6 else ("zayıf", (0, 0, 255))
            yazilar.append((f"{bpm_goster:.0f} BPM", (10, 8), 44, (255, 255, 255)))
            yazilar.append((f"Kalite: {kalite} ({snr_goster:.1f} dB)", (200, 30), 18, renk))
        fps = (len(fps_olcum) - 1) / (fps_olcum[-1] - fps_olcum[0]) if len(fps_olcum) > 1 else 0
        yazilar.append((f"Yöntem: {yontem}  [m]   FPS: {fps:.0f}", (w - 260, 8), 16, (200, 200, 200)))

        if kayit_bas is not None:
            kalan = KAYIT_S - (t - kayit_t0)
            cv2.circle(kare, (w - 250, 52), 7, (0, 0, 255), -1)
            yazilar.append((f"KAYIT {kalan:4.1f} sn", (w - 238, 42), 18, (0, 0, 255)))
            if kalan <= 0:
                kayit_yaz(top, kayit_bas, kayit_yolu)
                son_mesaj, mesaj_t = f"Kaydedildi: {kayit_yolu}", t
                print(son_mesaj, "| bitişteki tahmin:", f"{bpm_goster:.1f}" if bpm_goster else "-")
                kayit_bas = None
        else:
            yazilar.append(("[k] 30 sn kayıt   [q] çıkış", (w - 238, 42), 14, (160, 160, 160)))
        if son_mesaj and t - mesaj_t < 4:
            yazilar.append((son_mesaj, (10, h - 30), 18, (0, 255, 255)))

        sinyal_ciz(kare, sinyal, 10, h - 110, 300, 70)
        yazilar_ciz(kare, yazilar)
        cv2.imshow("Temassiz Nabiz Olcumu (rPPG)", kare)

        tus = cv2.waitKey(1) & 0xFF
        if tus in (ord("q"), 27):
            break
        if tus == ord("m"):
            yontem_i = (yontem_i + 1) % len(YONTEM_SIRASI)
            gecmis.clear()
            snr_gecmis.clear()
            bpm_goster = None
        if tus == ord("k") and kayit_bas is None and top.zaman:
            kayit_bas, kayit_t0, kayit_yolu = len(top.zaman) - 1, t, yeni_kayit_adi(a.kosul)

    # Kayıt bitmeden çıkıldıysa ve en az 10 sn toplandıysa yine de kaydet
    if kayit_bas is not None and top.zaman and top.zaman[-1] - kayit_t0 >= 10:
        kayit_yaz(top, kayit_bas, kayit_yolu)
        print(f"Kısmi kayıt kaydedildi: {kayit_yolu}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
