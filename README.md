# Kameradan Temassız Nabız Ölçümü (rPPG)

Sayısal Görüntü İşleme dersi dönem projesi. Karamanoğlu Mehmetbey Üniversitesi, Bilgisayar Mühendisliği Bölümü, 2026-2027 Güz Dönemi.

Sıradan bir laptop kamerasıyla, yüze hiçbir şey takmadan nabız ölçülür. Kalp her attığında yüzdeki kılcal damarlara gelen kan miktarı biraz artar. Hemoglobin ışığı soğurduğu için cilt rengi, gözle görülemeyecek kadar az da olsa periyodik olarak değişir (yaklaşık 1/255 gri seviye). Bu değişim yüz bölgelerinden çıkarılır, frekans alanına taşınır ve nabız (BPM) bulunur.

## İşlem hattı

```
Kamera karesi
  → Yüz bulma (YuNet, 5 nokta: gözler, burun, ağız köşeleri)
  → ROI: alın + sol yanak + sağ yanak (gözler arası mesafeye göre ölçekli)
  → Cilt maskesi (YCrCb eşikleme + morfolojik açma)
  → ROI ortalama RGB değeri  (mekânsal ortalama → gürültü √N kadar azalır)
  → Zaman serisi, sabit 30 Hz'e yeniden örnekleme
  → Nabız sinyali: GREEN / CHROM / POS
  → Trend giderme + Butterworth bant geçiren filtre (0.7–3.0 Hz = 42–180 BPM)
  → Welch güç spektrumu → en yüksek tepe × 60 = BPM   (+ SNR ile kalite)
```

| Yöntem | Fikir | Kaynak |
|---|---|---|
| GREEN | Yalnızca yeşil kanal | Verkruysse vd., 2008 |
| CHROM | Krominans: 3R−2G ve 1.5R+G−1.5B, ışık değişimini sadeleştirir | de Haan & Jeanne, 2013 |
| POS | RGB'yi cilt tonuna dik düzleme izdüşürür | Wang vd., 2017 |

## Kurulum

Python 3.9 veya üstü gerekir.

```bash
pip install -r requirements.txt
```

## Kullanım

```bash
# 1) Kodun doğru çalıştığını sentetik veriyle göster
python sentetik_test.py

# 2) Canlı demo (sunumda bu kullanılacak)
python canli_demo.py
#    m: yöntem değiştir   k: 30 sn kayıt   q: çıkış

# 3) Deney için kayıt toplama (koşul adıyla)
python canli_demo.py --kosul normal      # 'k' → kayitlar/normal_1.csv, normal_2.csv ...
python canli_demo.py --kosul los_isik
python canli_demo.py --kosul hareket
python canli_demo.py --kosul egzersiz

# 4) Tek bir kaydın/videonun ayrıntılı analizi (grafikler sonuclar/<ad>/ içine)
python video_analiz.py kayitlar/normal_1.csv --referans 74

# 5) Tüm deneyin değerlendirmesi (etiketler.csv doldurulduktan sonra)
python degerlendir.py etiketler.csv
```

## Deney protokolü

- **Referans:** Akıllı saat ya da parmak tipi pulse oksimetre kullanılır. Kayıt sırasında başta, ortada ve sonda okunan değerlerin ortalaması alınır. Cihaz yoksa arkadaşınız bilekten 30 saniye nabız sayar ve sonucu 2 ile çarpar.
- **Koşullar:** normal (iyi ışık, sabit duruş), los_isik (loş ışık), hareket (konuşma ve hafif baş hareketi), egzersiz (30 squat sonrası yüksek nabız), uzak (yaklaşık 1,5 m mesafe).
- Her kişi her koşulda 2 kayıt yapar: 2 kişi × 5 koşul × 2 kayıt = 20 kayıt.
- Her kaydın sonucu `etiketler.csv` dosyasına bir satır olarak yazılır:
  `dosya,referans_bpm,kosul,kisi`

Kayıtlar video olarak değil, iz (`.csv`) olarak saklanır. Bunun nedeni video sıkıştırmasının nabız sinyalini bozabilmesidir. Telefonla çekilmiş videolar da `etiketler.csv` dosyasına eklenebilir.

## Dosyalar

| Dosya | Görev |
|---|---|
| `rppg/yuz.py` | Yüz bulma, ROI, cilt maskesi |
| `rppg/yontemler.py` | GREEN, CHROM, POS |
| `rppg/sinyal.py` | Yeniden örnekleme, filtre, FFT/Welch, SNR |
| `rppg/analiz.py` | RGB izi toplama ve BPM hesaplama |
| `canli_demo.py` | Gerçek zamanlı ölçüm ve kayıt |
| `video_analiz.py` | Tek video/kayıt analizi ve grafikleri |
| `degerlendir.py` | MAE, RMSE, Pearson r, Bland-Altman, koşul ve bölge karşılaştırması |
| `sentetik_test.py` | Nabzı bilinen yapay veriyle doğrulama |
| `models/face_detection_yunet_2023mar.onnx` | YuNet yüz bulma modeli (OpenCV Zoo, MIT lisansı) |

## Kaynaklar

1. Verkruysse, W., Svaasand, L. O., & Nelson, J. S. (2008). Remote plethysmographic imaging using ambient light. *Optics Express*, 16(26), 21434–21445.
2. Poh, M. Z., McDuff, D. J., & Picard, R. W. (2010). Non-contact, automated cardiac pulse measurements using video imaging and blind source separation. *Optics Express*, 18(10), 10762–10774.
3. de Haan, G., & Jeanne, V. (2013). Robust pulse rate from chrominance-based rPPG. *IEEE Transactions on Biomedical Engineering*, 60(10), 2878–2886.
4. Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G. (2017). Algorithmic principles of remote PPG. *IEEE Transactions on Biomedical Engineering*, 64(7), 1479–1491.
5. Wu, W., Peng, H., & Yu, S. (2023). YuNet: A tiny millisecond-level face detector. *Machine Intelligence Research*, 20, 656–665.
