# ---------------------------------------------------------
# GÖRÜNTÜ İŞLEME İLE DUMAN / YANGIN TESPİT PROJESİ
# ADIM 4: Videoda Yangın (Alev) Renginin Gerçek Zamanlı Tespiti
# ---------------------------------------------------------

import cv2

# 1) Video kaynağı seçimi ------------------------------------
# 0 = kamera
# "video.mp4" = video dosyası
video_source = "fire_video_(1).avi"

cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print("Video kaynağı açılamadı!")
    exit()

print("Video başladı. Çıkmak için Q'ya basın.")

# 2) Alev renginin HSV aralıkları ----------------------------
lower_fire = (0, 80, 80)
upper_fire = (50, 255, 255)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video bitti veya kare okunamadı.")
        break

    # BGR → HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Alev maskesi
    mask = cv2.inRange(hsv, lower_fire, upper_fire)

    # Maskeyi renkle birleştirme
    fire_only = cv2.bitwise_and(frame, frame, mask=mask)

    # 3) Sonuçları gösterme ---------------------------------
    cv2.imshow("Orijinal", frame)
    cv2.imshow("Alev Maskesi", mask)
    cv2.imshow("Sadece Alev", fire_only)

    # Q ile çıkış
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
