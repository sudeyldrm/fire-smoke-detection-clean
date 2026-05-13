import os
import shutil
import tensorflow as tf

# Proje ve klasör yolları
PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIZINI = os.path.join(PROJE_DIZINI, "data", "merged")
BAD_DIZINI = os.path.join(PROJE_DIZINI, "data", "bad_images")

os.makedirs(BAD_DIZINI, exist_ok=True)

print("Kontrol edilen klasör:", DATA_DIZINI)
print("Sorunlu dosyalar şu klasöre taşınacak:", BAD_DIZINI)

GEÇERLİ_UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

sorunlu_sayac = 0

for klasor, _, dosyalar in os.walk(DATA_DIZINI):
    for dosya in dosyalar:
        tam_yol = os.path.join(klasor, dosya)
        ext = os.path.splitext(dosya)[1].lower()

        sorunlu = False

        # 1) Uzantı kontrolü
        if ext not in GEÇERLİ_UZANTILAR:
            print("[UZANTI HATALI] ->", tam_yol)
            sorunlu = True
        else:
            # 2) TF ile gerçekten okunabiliyor mu?
            try:
                img_bytes = tf.io.read_file(tam_yol)
                _ = tf.image.decode_image(img_bytes)
            except Exception as e:
                print("[OKUNAMADI] ->", tam_yol)
                print("    Hata:", e)
                sorunlu = True

        if sorunlu:
            # DATA_DIZINI'ne göre bağıl yolu bul
            rel_path = os.path.relpath(tam_yol, DATA_DIZINI)
            hedef_yol = os.path.join(BAD_DIZINI, rel_path)

            # Hedef klasörü oluştur
            os.makedirs(os.path.dirname(hedef_yol), exist_ok=True)

            print("   Taşınıyor ->", hedef_yol)
            shutil.move(tam_yol, hedef_yol)
            sorunlu_sayac += 1

print("\nToplam taşınan sorunlu dosya sayısı:", sorunlu_sayac)
print("İşlem tamamlandı.")
