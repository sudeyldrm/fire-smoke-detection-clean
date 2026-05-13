# ---------------------------------------------------------
# GÖRÜNTÜ İŞLEME İLE DUMAN / YANGIN TESPİT PROJESİ
# ADIM 5: Videoda aynı anda ALEV + DUMAN tespiti
# ---------------------------------------------------------

import cv2

video_source =  "smoke_video_(14).avi "  # Kamera yerine video dosyası için:  "yangin.mp4"
cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print("Video açılamadı!")
    exit()

print("Video başladı. Çıkmak için Q'ya basın.")

# --- ALEV HSV ARALIĞI -------------------------------------------------------
lower_fire = (0, 80, 80)
upper_fire = (50, 255, 255)

# --- DUMAN HSV ARALIĞI ------------------------------------------------------
# S (saturation) düşük = gri ton
# V (parlaklık) orta-yüksek = görünürlük
lower_smoke = (0, 0, 50)
upper_smoke = (180, 80, 255)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video bitti!")
        break

    # BGR → HSV dönüşümü
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Maske üretimi
    fire_mask  = cv2.inRange(hsv, lower_fire, upper_fire)
    smoke_mask = cv2.inRange(hsv, lower_smoke, upper_smoke)

    # Maskeleme uygulanmış görüntüler
    fire_only  = cv2.bitwise_and(frame, frame, mask=fire_mask)
    smoke_only = cv2.bitwise_and(frame, frame, mask=smoke_mask)

    # Pencerelerde göster
    cv2.imshow("Orijinal", frame)
    cv2.imshow("Alev Maskesi", fire_mask)
    cv2.imshow("Alev Alanlari", fire_only)
    cv2.imshow("Duman Maskesi", smoke_mask)
    cv2.imshow("Duman Alanlari", smoke_only)

    # Q ile çıkış
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
