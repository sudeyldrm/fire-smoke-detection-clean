import os
import tensorflow as tf

# Proje kökündeki "data/merged" klasörünü işaret ediyor
PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIZINI = os.path.join(PROJE_DIZINI, "data", "merged")

print("Kontrol edilen klasör:", DATA_DIZINI)

# TensorFlow'un desteklediği görüntü uzantıları
GEÇERLİ_UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

bozuk_dosya_sayisi = 0

for klasor, _, dosyalar in os.walk(DATA_DIZINI):
    for dosya in dosyalar:
        tam_yol = os.path.join(klasor, dosya)
        ext = os.path.splitext(dosya)[1].lower()

        # 1) Uzantı kontrolü
        if ext not in GEÇERLİ_UZANTILAR:
            print("[UZANTI HATALI] ->", tam_yol)
            bozuk_dosya_sayisi += 1
            continue

        # 2) Gerçekten okunabiliyor mu?
        try:
            img_bytes = tf.io.read_file(tam_yol)
            _ = tf.image.decode_image(img_bytes)
        except Exception as e:
            print("[OKUNAMADI] ->", tam_yol)
            print("    Hata:", e)
            bozuk_dosya_sayisi += 1

print("\nToplam sorunlu dosya sayısı:", bozuk_dosya_sayisi)
print("Kontrol tamamlandı.")
