"""
02_gorsel_maske_analizi_yap.py
python src/02_gorsel_maske_analizi_yap.py

Bu dosya fire/smoke/natural klasörlerindeki her görüntüyü işler:

- HSV renk uzayında fire ve smoke maskeleri çıkardık
- Beyaz piksel sayılarını hesaplar
- Eşik + oran + parlaklık ile görüntünün fire / smoke / natural olup olmadığını tahmin ettik
- Sonuçları CSV olarak outputs klasörüne kaydeder
"""

import os
import cv2
import numpy as np
import pandas as pd

PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MERGED_DIZINI = os.path.join(PROJE_DIZINI, "data", "merged")
OUTPUT_DIR = os.path.join(PROJE_DIZINI, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CSV_YOLU = os.path.join(OUTPUT_DIR, "veri_analizi_sonuc_gelismis.csv")
FOTO_KLASORLERI = ["fire", "smoke", "natural"]

# 🔥 Fire HSV aralıkları (kırmızı wrap fix)
ALT_FIRE_1 = (0, 80, 200)
UST_FIRE_1 = (25, 255, 255)
ALT_FIRE_2 = (160, 80, 200)
UST_FIRE_2 = (180, 255, 255)

# 🌫 Smoke HSV (düşük doygunluk + orta/yüksek parlaklık)
ALT_SMOKE = (0, 0, 80)
UST_SMOKE = (180, 80, 255)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# ✅ 05'ten gelen en iyi eşikler (piksel tabanlı)
FIRE_ESIK = 500
SMOKE_ESIK = 17500

# Natural kararında kullanılan küçük eşikler (piksel tabanlı)
NAT_FIRE_MAX = 1500
NAT_SMOKE_MAX = 3000
NAT_BRIGHT_MAX = 170


def temizle_maske(mask):
    # önce gürültü sil, sonra boşluk doldur
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def tek_gorseli_isle(gorsel_yolu, gercek_etiket):
    img = cv2.imread(gorsel_yolu)
    if img is None:
        print("Okunamadı:", gorsel_yolu)
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # -----------------------------
    # 1) Fire mask (2 aralık)
    # -----------------------------
    fire_mask1 = cv2.inRange(hsv, ALT_FIRE_1, UST_FIRE_1)
    fire_mask2 = cv2.inRange(hsv, ALT_FIRE_2, UST_FIRE_2)
    fire_mask = cv2.bitwise_or(fire_mask1, fire_mask2)
    fire_mask = temizle_maske(fire_mask)
    fire_pixels = cv2.countNonZero(fire_mask)

    # -----------------------------
    # 2) Smoke mask
    # -----------------------------
    smoke_mask = cv2.inRange(hsv, ALT_SMOKE, UST_SMOKE)
    smoke_mask = temizle_maske(smoke_mask)
    smoke_pixels = cv2.countNonZero(smoke_mask)

    # -----------------------------
    # 3) Yardımcı büyüklükler
    # -----------------------------
    mean_brightness = float(img.mean())

    # oranlar (0'a bölme hatasını engellemek için +1)
    fire_vs_smoke = fire_pixels / (smoke_pixels + 1)
    smoke_vs_fire = smoke_pixels / (fire_pixels + 1)

    # -----------------------------
    # 4) Karar kuralları (05'e uyumlu)
    # -----------------------------
    tahmin = "natural"
    reason = "default"
    conf = 0.5

    # (A) İkisi de düşük + çok parlak değil -> natural
    if fire_pixels < NAT_FIRE_MAX and smoke_pixels < NAT_SMOKE_MAX and mean_brightness < NAT_BRIGHT_MAX:
        tahmin = "natural"
        reason = "low_fire_low_smoke_low_brightness"
        conf = 0.7

    # (B) Fire baskınsa: piksel eşiğini geçsin + smoke'a göre belirgin yüksek olsun
    elif fire_pixels > FIRE_ESIK and fire_vs_smoke > 1.6:
        tahmin = "fire"
        reason = "fire_pixels_high_and_dominant"
        conf = 0.85

    # (C) Smoke baskınsa: piksel eşiğini geçsin + fire'a göre belirgin yüksek olsun
    elif smoke_pixels > SMOKE_ESIK and smoke_vs_fire > 1.3:
        tahmin = "smoke"
        reason = "smoke_pixels_high_and_dominant"
        conf = 0.85

    # (D) İkisi de yüksek ama oran net değilse: büyük olana kay
    elif smoke_pixels > SMOKE_ESIK and smoke_pixels > fire_pixels:
        tahmin = "smoke"
        reason = "both_high_smoke_bigger"
        conf = 0.6
    elif fire_pixels > FIRE_ESIK:
        tahmin = "fire"
        reason = "both_high_fire_bigger"
        conf = 0.6
    else:
        tahmin = "natural"
        reason = "no_rule_matched"
        conf = 0.5

    return {
        "dosya": gorsel_yolu,
        "gercek_etiket": gercek_etiket,
        "fire_piksel": int(fire_pixels),
        "smoke_piksel": int(smoke_pixels),
        "img_ortalama_parlaklik": mean_brightness,
        "fire_vs_smoke": float(fire_vs_smoke),
        "smoke_vs_fire": float(smoke_vs_fire),
        "tahmin": tahmin,
        "reason": reason,
        "conf": conf,
    }


if __name__ == "__main__":
    sonuc_listesi = []

    for klasor in FOTO_KLASORLERI:
        klasor_yolu = os.path.join(MERGED_DIZINI, klasor)
        if not os.path.exists(klasor_yolu):
            print(f"⚠️ Klasör yok: {klasor_yolu}")
            continue

        print(f"--> {klasor} işleniyor...")

        for dosya in os.listdir(klasor_yolu):
            if not dosya.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            tam_yol = os.path.join(klasor_yolu, dosya)
            bilgi = tek_gorseli_isle(tam_yol, klasor)
            if bilgi:
                sonuc_listesi.append(bilgi)

    df = pd.DataFrame(sonuc_listesi)
    df.to_csv(CSV_YOLU, index=False, encoding="utf-8")

    print("\nAnaliz tamamlandı.")
    print("CSV kaydedildi:", CSV_YOLU)
    print("Toplam işlenen görüntü:", len(df))
    print(f"Kullanılan eşikler -> FIRE_ESIK={FIRE_ESIK}, SMOKE_ESIK={SMOKE_ESIK}")
