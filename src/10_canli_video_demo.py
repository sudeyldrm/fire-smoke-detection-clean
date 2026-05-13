"""
10_canli_video_demo.py
---------------------
Eğitilmiş CNN modeli ile:
- Webcam
- veya video dosyası

üzerinden gerçek zamanlı fire / smoke / natural tahmini yapar.
"""

import cv2
import numpy as np
import tensorflow as tf
import os

# -------------------------------------------------
# 1) Model ve sabitler
# -------------------------------------------------
PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_YOLU = os.path.join(PROJE_DIZINI, "models", "cnn_fire_smoke_natural.keras")

IMG_SIZE = (224, 224)
CLASS_NAMES = ["fire", "natural", "smoke"]  # eğitim sırası ile aynı olmalı

# Modeli yükle
print("Model yükleniyor...")
model = tf.keras.models.load_model(MODEL_YOLU)
print("Model yüklendi.")

# -------------------------------------------------
# 2) Video kaynağı
# -------------------------------------------------
# Webcam için:
cap = cv2.VideoCapture(0)

# Eğer video dosyası kullanmak istersen:
# cap = cv2.VideoCapture("ornek_video.mp4")

if not cap.isOpened():
    print("❌ Kamera / video açılamadı.")
    exit()

# -------------------------------------------------
# 3) Canlı döngü
# -------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Görüntüyü kopyala (orijinali bozmamak için)
    display = frame.copy()

    # CNN için ön işleme
    img = cv2.resize(frame, IMG_SIZE)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    # Tahmin
    preds = model.predict(img, verbose=0)[0]
    class_id = np.argmax(preds)
    label = CLASS_NAMES[class_id]
    confidence = preds[class_id]

    # Ekrana yazı
    text = f"{label.upper()}  ({confidence*100:.1f}%)"
    color = (0, 255, 0)

    if label == "fire":
        color = (0, 0, 255)
    elif label == "smoke":
        color = (0, 255, 255)

    cv2.putText(
        display,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2,
        cv2.LINE_AA,
    )

    cv2.imshow("Fire / Smoke Detection - CNN", display)

    # q ile çık
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
