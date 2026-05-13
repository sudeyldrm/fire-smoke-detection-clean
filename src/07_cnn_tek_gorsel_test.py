import os
import sys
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


def yukle_ve_hazirla(img_path):
    """
    Tek bir görüntüyü:
    - 224x224'e ölçekler
    - [0, 1] aralığına normalleştirir
    - (1, 224, 224, 3) şekline getirir (batch boyutu 1)
    """
    img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
    img_array = tf.keras.utils.img_to_array(img)
    img_array = img_array / 255.0  # modeldeki Rescaling ile uyumlu
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def main():
    if len(sys.argv) < 2:
        print("Kullanım:")
        print("  python src\\07_cnn_tek_gorsel_test.py C:\\path\\to\\image.jpg")
        return

    img_path = sys.argv[1]

    if not os.path.isfile(img_path):
        print("Hata: Dosya bulunamadı ->", img_path)
        return

    print("Yüklenecek model:", MODEL_YOLU)
    model = tf.keras.models.load_model(MODEL_YOLU)

    print("Görüntü hazırlanıyor:", img_path)
    img_batch = yukle_ve_hazirla(img_path)

    print("Tahmin yapılıyor...\n")
    preds = model.predict(img_batch, verbose=0)[0]  # (3,) vektör

    # Olasılıkları yazdır
    for sinif_adi, olasilik in zip(CLASS_NAMES, preds):
        print(f"{sinif_adi:8s}: {olasilik * 100:5.2f}%")

    tahmin_ind = int(np.argmax(preds))
    tahmin_sinif = CLASS_NAMES[tahmin_ind]
    tahmin_olas = preds[tahmin_ind] * 100

    print("\n------------------------------")
    print(f"Tahmin edilen sınıf : {tahmin_sinif}")
    print(f"Olasılık           : {tahmin_olas:5.2f}%")
    print("------------------------------")


if __name__ == "__main__":
    main()
