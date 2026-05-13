import os
import sys
import cv2
import numpy as np
import tensorflow as tf

# ---------------------------------------------------
# Yol tanımları
# ---------------------------------------------------
PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_YOLU = os.path.join(PROJE_DIZINI, "models", "cnn_fire_smoke_natural.keras")

IMG_SIZE = (224, 224)

# 06_cnn_egitim.py çıktısına göre sınıf sırası:
# Sınıf isimleri: ['fire', 'natural', 'smoke']
CLASS_NAMES = ["fire", "natural", "smoke"]


def hazirla_frame_bgr(frame_bgr):
    """
    OpenCV'den gelen BGR frame'i:
    - RGB'ye çevirir
    - 224x224'e resize eder
    - [0, 1] aralığına normalleştirir
    - (1, 224, 224, 3) (batch boyutu 1) hale getirir
    """
    # BGR -> RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Resize
    resized = cv2.resize(frame_rgb, IMG_SIZE)

    # Float ve normalizasyon
    img_array = resized.astype("float32") / 255.0

    # Batch boyutu ekle
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def main():
    if len(sys.argv) < 2:
        print("Kullanım:")
        print("  python src\\08_cnn_opencv_gorsel.py C:\\path\\to\\image.jpg")
        return

    img_path = sys.argv[1]

    if not os.path.isfile(img_path):
        print("Hata: Dosya bulunamadı ->", img_path)
        return

    print("Model yükleniyor:", MODEL_YOLU)
    model = tf.keras.models.load_model(MODEL_YOLU)

    print("Görüntü okunuyor:", img_path)
    frame = cv2.imread(img_path)

    if frame is None:
        print("OpenCV resmi okuyamadı (None döndü). Dosya bozuk veya format desteklenmiyor olabilir.")
        return

    # Tahmin için frame'i hazırla
    img_batch = hazirla_frame_bgr(frame)

    print("Tahmin yapılıyor...\n")
    preds = model.predict(img_batch, verbose=0)[0]  # (3,) vektör

    # En yüksek olasılıklı sınıf
    tahmin_ind = int(np.argmax(preds))
    tahmin_sinif = CLASS_NAMES[tahmin_ind]
    tahmin_olas = preds[tahmin_ind] * 100

    # Konsola yaz
    for sinif_adi, olasilik in zip(CLASS_NAMES, preds):
        print(f"{sinif_adi:8s}: {olasilik * 100:5.2f}%")

    print("\n------------------------------")
    print(f"Tahmin edilen sınıf : {tahmin_sinif}")
    print(f"Olasılık           : {tahmin_olas:5.2f}%")
    print("------------------------------")

    # Görselin üstüne yazı yaz
    text = f"{tahmin_sinif} ({tahmin_olas:4.1f}%)"

    # Yazıyı sol üst köşeye koyalım
    org = (10, 30)  # (x, y)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.9
    color = (0, 255, 0)  # BGR -> yeşil
    thickness = 2

    cv2.putText(frame, text, org, font, font_scale, color, thickness, cv2.LINE_AA)

    # Pencereyi göster
    cv2.imshow("CNN Tahmin - Fire/Smoke/Natural", frame)
    print("\nPencereyi kapatmak için herhangi bir tuşa bas (OpenCV penceresi seçili iken)...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
