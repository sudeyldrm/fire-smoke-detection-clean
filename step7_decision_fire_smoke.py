# ---------------------------------------------------------
# GÖRÜNTÜ İŞLEME İLE DUMAN / YANGIN TESPİT PROJESİ
# ADIM 7: Alev + Duman için karar verme (var / yok)
#         ve sonucu videonun üzerine yazma
# ---------------------------------------------------------

import cv2
import numpy as np

# 1) Video kaynağı
video_source = "fire_video_(68).avi"  # Kamera için 0, video dosyası için: "yangin.mp4"
cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print("Video açılamadı!")
    exit()

print("Video başladı. Çıkış için Q'ya basın.")

# 2) HSV aralıkları
lower_fire = (0, 80, 80)
upper_fire = (50, 255, 255)

lower_smoke = (0, 0, 50)
upper_smoke = (180, 80, 255)

# 3) Morfolojik işlemler için kernel
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# 4) Karar için eşik değerleri
# Not: Bu değerler kaba başlangıç tahminidir, videona göre değiştirmen gerekebilir.
FIRE_THRESHOLD = 1500   # Alev maskesindeki beyaz piksel sayısı bu değerden büyükse "yangın var" kabul et
SMOKE_THRESHOLD = 3000  # Duman maskesi için benzer mantık

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video bitti veya kare okunamadı.")
        break

    # BGR -> HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Ham maskeler
    fire_mask_raw  = cv2.inRange(hsv, lower_fire,  upper_fire)
    smoke_mask_raw = cv2.inRange(hsv, lower_smoke, upper_smoke)

    # Morfolojik filtreleme (basit bir versiyon)
    fire_open  = cv2.morphologyEx(fire_mask_raw, cv2.MORPH_OPEN,  kernel, iterations=1)
    fire_clean = cv2.morphologyEx(fire_open,     cv2.MORPH_CLOSE, kernel, iterations=2)

    smoke_blur  = cv2.GaussianBlur(smoke_mask_raw, (5, 5), 0)
    smoke_open  = cv2.morphologyEx(smoke_blur, cv2.MORPH_OPEN, kernel, iterations=1)
    smoke_clean = cv2.morphologyEx(smoke_open, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 5) Maske üzerindeki beyaz piksel sayılarını hesaplama
    fire_pixels  = cv2.countNonZero(fire_clean)
    smoke_pixels = cv2.countNonZero(smoke_clean)

    # 6) Karar değişkenleri (başta False)
    fire_detected  = fire_pixels  > FIRE_THRESHOLD
    smoke_detected = smoke_pixels > SMOKE_THRESHOLD

    # 7) Kararı ekrana yazdırma ---------------------------------------------

    output_frame = frame.copy()  # Orijinal görüntü üzerinde yazı yazmak için kopya aldık

    # Sol üst köşeye yangın bilgisi
    if fire_detected:
        cv2.putText(
            output_frame,
            "YANGIN TESPIT EDILDI",
            (20, 40),                # yazinin konumu (x,y)
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,                     # yazi boyutu
            (0, 0, 255),             # BGR: kirmizi
            2,                       # kalinlik
            cv2.LINE_AA
        )
    else:
        cv2.putText(
            output_frame,
            "Yangin: YOK",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),             # BGR: yesil
            2,
            cv2.LINE_AA
        )

    # Sol alt köşeye duman bilgisi
    if smoke_detected:
        cv2.putText(
            output_frame,
            "DUMAN TESPIT EDILDI",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (200, 200, 200),         # acik gri
            2,
            cv2.LINE_AA
        )
    else:
        cv2.putText(
            output_frame,
            "Duman: YOK",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),         # beyaz
            2,
            cv2.LINE_AA
        )

    # İstersen maske görüntülerini de küçük pencerelerde gösterebiliriz
    fire_only  = cv2.bitwise_and(frame, frame, mask=fire_clean)
    smoke_only = cv2.bitwise_and(frame, frame, mask=smoke_clean)

    cv2.imshow("Cikis Goruntusu (Karar Yazili)", output_frame)
    cv2.imshow("Alev Maskesi", fire_clean)
    cv2.imshow("Duman Maskesi", smoke_clean)
    cv2.imshow("Sadece Alev", fire_only)
    cv2.imshow("Sadece Duman", smoke_only)

    # Q ile cikis
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
