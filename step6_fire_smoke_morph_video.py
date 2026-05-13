# ---------------------------------------------------------
# GÖRÜNTÜ İŞLEME İLE DUMAN / YANGIN TESPİT PROJESİ
# ADIM 6: Morfolojik işlemlerle (opening/closing)
#         ALEV + DUMAN maskelerini daha temiz hale getirme
# ---------------------------------------------------------

import cv2
import numpy as np

# 1) Video kaynağı
video_source = "smoke_video_(13).avi"      # Kamera için 0, video dosyası için "yangin.mp4" yazabilirsin
cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print("Video açılamadı!")
    exit()

print("Video başladı. Çıkış için Q'ya basın.")

# 2) HSV aralıkları (aynı kaldı)
lower_fire = (0, 80, 80)
upper_fire = (50, 255, 255)

lower_smoke = (0, 0, 50)
upper_smoke = (180, 80, 255)

# 3) Morfolojik işlemler için çekirdek (kernel) tanımı
#    5x5 boyutunda eliptik bir kernel: küçük gürültüleri yok edip,
#    gerçek bölgeleri daha düzgün hale getirir.
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video bitti veya kare okunamadı.")
        break

    # --- BGR -> HSV dönüşümü -------------------------------------------------
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # --- Ham (filtrelenmemiş) maskeler --------------------------------------
    fire_mask_raw  = cv2.inRange(hsv, lower_fire,  upper_fire)
    smoke_mask_raw = cv2.inRange(hsv, lower_smoke, upper_smoke)

    # --- 4) Morfolojik filtreleme -------------------------------------------
    # ALEV MASKESİ İÇİN:
    # - Opening (açma): küçük beyaz gürültüleri temizler
    # - Closing (kapama): içindeki küçük siyah boşlukları doldurur
    fire_open  = cv2.morphologyEx(fire_mask_raw, cv2.MORPH_OPEN,  kernel, iterations=2)
    fire_clean = cv2.morphologyEx(fire_open,     cv2.MORPH_CLOSE, kernel, iterations=2)

    # DUMAN MASKESİ İÇİN:
    # Duman daha geniş ve yumuşak alanlar olduğu için
    # biraz daha blur + opening yapmak genelde iyi sonuç verir.
    smoke_blur  = cv2.GaussianBlur(smoke_mask_raw, (5, 5), 0)
    smoke_open  = cv2.morphologyEx(smoke_blur, cv2.MORPH_OPEN, kernel, iterations=2)
    smoke_clean = cv2.morphologyEx(smoke_open, cv2.MORPH_CLOSE, kernel, iterations=1)

    # --- 5) Temiz maskeleri renkle birleştirme ------------------------------
    fire_only  = cv2.bitwise_and(frame, frame, mask=fire_clean)
    smoke_only = cv2.bitwise_and(frame, frame, mask=smoke_clean)

    # --- 6) Sonuçları pencerede gösterme ------------------------------------
    # Sol üst: orijinal
    cv2.imshow("Orijinal", frame)

    # Sağ üst: alev maskesi (temizlenmiş)
    cv2.imshow("Alev Maskesi (Temiz)", fire_clean)

    # Sol alt: duman maskesi (temizlenmiş)
    cv2.imshow("Duman Maskesi (Temiz)", smoke_clean)

    # Sağ alt: renkli olarak sadece alev ve sadece duman bölgeleri
    cv2.imshow("Sadece Alev (Renki)", fire_only)
    cv2.imshow("Sadece Duman (Renki)", smoke_only)

    # Q ile çıkış
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
