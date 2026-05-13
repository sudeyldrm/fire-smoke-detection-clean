# ---------------------------------------------------------
# GÖRÜNTÜ İŞLEME İLE DUMAN / YANGIN TESPİT PROJESİ
# ADIM 3: Bir resim üzerinde yangın (alev) renklerini
#         HSV renk uzayında maskeleme
#
# Bu dosya: step3_color_mask.py
# Amaç:
#   - BGR görüntüyü HSV'ye dönüştürmeyi öğrenmek
#   - HSV renk uzayında kırmızı / turuncu ton aralıkları tanımlamak
#   - cv2.inRange ile maske çıkarıp sadece alev bölgelerini görmek
# ---------------------------------------------------------

import cv2  # OpenCV kütüphanesi
import os   # Dosya kontrolü için

# --- 1) Girdi resmin yolunu tanımlayalım ------------------------------------

image_path = "Datacluster Fire and Smoke Sample (9).jpg"  # Yangın/duman içeren bir test görüntüsü kullanırsan çok daha anlamlı olur

if not os.path.exists(image_path):
    print(f"'{image_path}' bulunamadı. Lütfen proje klasörüne bu isimde bir resim ekleyin.")
    exit()

# --- 2) Resmi BGR formatında okuyalım ---------------------------------------

img_bgr = cv2.imread(image_path)

if img_bgr is None:
    print("Resim okuma başarısız!")
    exit()

# --- 3) BGR -> HSV renk uzayı dönüşümü --------------------------------------

# OpenCV'de görüntüler varsayılan olarak BGR formatındadır.
# HSV (Hue - Saturation - Value) renk uzayı, renk tabanlı maskeleme için daha kullanışlıdır.
img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

# --- 4) Yangın (alev) için yaklaşık renk aralığı tanımlayalım ---------------

# Not: Bu aralıklar örnek değerlerdir, sahneye göre ayarlamak (tuning) gerekebilir.
# Hue (H): 0-50 civarı kırmızı-turuncu-sarı tonlarını kapsar.
# Saturation (S): yüksek (alev genelde canlı renklidir)
# Value (V): yüksek (parlak bölgeler)
lower_fire = (0, 80, 80)    # (H_min, S_min, V_min)
upper_fire = (50, 255, 255) # (H_max, S_max, V_max)

# --- 5) cv2.inRange ile bu aralıkta kalan pikseller için maske üretelim -----

# img_hsv'deki her piksel için:
#   - Eğer lower_fire <= piksel <= upper_fire ise -> maske değeri 255 (beyaz)
#   - değilse -> maske değeri 0 (siyah)
fire_mask = cv2.inRange(img_hsv, lower_fire, upper_fire)

# --- 6) Maske ile sadece alev bölgelerini görüntüleyelim --------------------

# cv2.bitwise_and:
#   - Orijinal görüntü ile maske kullanarak AND işlemi yapar.
#   - Maske 255 olan yerlerde orijinal görüntü kalır, 0 olan yerler siyah olur.
fire_only = cv2.bitwise_and(img_bgr, img_bgr, mask=fire_mask)

# --- 7) Sonuçları ekranda gösterelim ----------------------------------------

# Orijinal görüntü
cv2.imshow("Orijinal Goruntu (BGR)", img_bgr)

# Sadece maske (siyah-beyaz)
cv2.imshow("Alev Maskesi (Siyah-Beyaz)", fire_mask)

# Maske uygulanmış renkli görüntü
cv2.imshow("Sadece Alev Bölgeleri (Renki)", fire_only)

print("Pencereleri kapatmak için herhangi bir tuşa basın.")
cv2.waitKey(0)
cv2.destroyAllWindows()
