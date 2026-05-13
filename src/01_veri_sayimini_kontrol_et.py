"""
01_veri_sayimini_kontrol_et.py
python src\01_veri_sayimini_kontrol_et.py

Bu dosya data/merged klasörünün içindeki tüm alt klasörlerde
kaç adet görüntü olduğunu sayar ve ekrana yazdırır.

Amaç: Veri setindeki dağılımı görmek ve raporda kullanmak.
"""

import os

# Proje kök dizinini bul
PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MERGED_DIZINI = os.path.join(PROJE_DIZINI, "data", "merged")

# Sayılması gereken klasörler
KLASORLER = ["fire", "smoke", "natural", "fire_video", "smoke_video", "natural_video"]


def klasordeki_gorsel_sayisini_bul(klasor_yolu):
    """Klasördeki .jpg/.png görselleri sayar."""
    if not os.path.exists(klasor_yolu):
        return 0

    sayac = 0
    for dosya in os.listdir(klasor_yolu):
        if dosya.lower().endswith((".jpg", ".jpeg", ".png")):
            sayac += 1
    return sayac


if __name__ == "__main__":
    print("=== VERİ SETİ GÖRÜNTÜ SAYILARI ===")

    toplam = 0
    for klasor in KLASORLER:
        yol = os.path.join(MERGED_DIZINI, klasor)
        adet = klasordeki_gorsel_sayisini_bul(yol)
        print(f"{klasor:<15}: {adet}")
        toplam += adet

    print("-" * 35)
    print(f"TOPLAM GÖRÜNTÜ SAYISI: {toplam}")
