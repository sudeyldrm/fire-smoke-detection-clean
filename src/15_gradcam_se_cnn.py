"""
15_gradcam_se_cnn.py
--------------------

Amaç:
- Eğitilmiş SE-CNN modelinin bir görüntüde hangi bölgelere odaklandığını göstermek.
- Grad-CAM benzeri heatmap üretmek.
- Sunumda "model kararını açıklama" kısmı için kullanılacaktır.

Kullanım:
python src\\15_gradcam_se_cnn.py "C:\\path\\to\\image.jpg"

Çıktılar:
- outputs/gradcam_sonuc.png
"""

import os
import sys
import cv2
import numpy as np
import tensorflow as tf


# -------------------------------------------------
# 1) Yol ve sabitler
# -------------------------------------------------
PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_YOLU = os.path.join(PROJE_DIZINI, "models", "se_cnn_fire_smoke_natural.keras")
OUTPUTS_DIZINI = os.path.join(PROJE_DIZINI, "outputs")

os.makedirs(OUTPUTS_DIZINI, exist_ok=True)

IMG_SIZE = (224, 224)
CLASS_NAMES = ["fire", "natural", "smoke"]

# 13_gelistirilmis_se_cnn_egitim.py içindeki son Conv2D katmanı
LAST_CONV_LAYER_NAME = "block4_conv1_conv"


# -------------------------------------------------
# 2) Görsel hazırlama
# -------------------------------------------------
def load_image_for_model(image_path):
    """
    Modelin içinde Rescaling(1/255) olduğu için burada /255 yapmıyoruz.
    Görseli 0-255 aralığında modele veriyoruz.
    """
    img_bgr = cv2.imread(image_path)

    if img_bgr is None:
        raise ValueError(f"Görsel okunamadı: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb_resized = cv2.resize(img_rgb, IMG_SIZE)

    img_array = img_rgb_resized.astype("float32")
    img_batch = np.expand_dims(img_array, axis=0)

    return img_bgr, img_rgb_resized, img_batch


# -------------------------------------------------
# 3) Grad-CAM üretme
# -------------------------------------------------
def make_gradcam_heatmap(model, img_batch, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_batch)

        if pred_index is None:
            pred_index = tf.argmax(predictions[0])

        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)

    max_val = tf.reduce_max(heatmap)

    if max_val == 0:
        return np.zeros_like(heatmap.numpy())

    heatmap = heatmap / max_val

    return heatmap.numpy()


# -------------------------------------------------
# 4) Heatmap'i görüntü üzerine bindirme
# -------------------------------------------------
def overlay_heatmap(original_bgr, heatmap, alpha=0.40):
    h, w = original_bgr.shape[:2]

    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(original_bgr, 1 - alpha, heatmap_color, alpha, 0)

    return overlay, heatmap_color


# -------------------------------------------------
# 5) Ana çalışma
# -------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Kullanım:")
        print('python src\\15_gradcam_se_cnn.py "C:\\path\\to\\image.jpg"')
        return

    image_path = sys.argv[1]

    if not os.path.exists(image_path):
        print("Hata: Görsel bulunamadı:", image_path)
        return

    if not os.path.exists(MODEL_YOLU):
        print("Hata: Model bulunamadı:", MODEL_YOLU)
        return

    print("Model yükleniyor:", MODEL_YOLU)
    model = tf.keras.models.load_model(MODEL_YOLU)
    print("Model yüklendi.")

    print("Görsel hazırlanıyor:", image_path)
    original_bgr, resized_rgb, img_batch = load_image_for_model(image_path)

    print("Tahmin yapılıyor...")
    preds = model.predict(img_batch, verbose=0)[0]

    pred_index = int(np.argmax(preds))
    pred_label = CLASS_NAMES[pred_index]
    pred_conf = float(preds[pred_index])

    print("\n=== Tahmin Sonucu ===")
    for class_name, prob in zip(CLASS_NAMES, preds):
        print(f"{class_name:8s}: {prob * 100:5.2f}%")

    print("-----------------------------")
    print(f"Tahmin edilen sınıf: {pred_label}")
    print(f"Güven oranı       : {pred_conf * 100:.2f}%")
    print("-----------------------------")

    print("\nGrad-CAM heatmap oluşturuluyor...")
    heatmap = make_gradcam_heatmap(
        model=model,
        img_batch=img_batch,
        last_conv_layer_name=LAST_CONV_LAYER_NAME,
        pred_index=pred_index
    )

    overlay, heatmap_color = overlay_heatmap(original_bgr, heatmap)

    # Görsel üzerine yazı ekle
    text = f"{pred_label.upper()} ({pred_conf * 100:.1f}%)"

    if pred_label == "fire":
        color = (0, 0, 255)
    elif pred_label == "smoke":
        color = (0, 255, 255)
    else:
        color = (0, 255, 0)

    cv2.putText(
        overlay,
        text,
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        color,
        3,
        cv2.LINE_AA
    )

    # Yan yana görüntü: orijinal + heatmap + overlay
    original_resized = cv2.resize(original_bgr, (overlay.shape[1], overlay.shape[0]))

    combined = np.hstack([
        original_resized,
        heatmap_color,
        overlay
    ])

    out_path = os.path.join(OUTPUTS_DIZINI, "gradcam_sonuc.png")
    cv2.imwrite(out_path, combined)

    print("Grad-CAM sonucu kaydedildi:", out_path)

    cv2.imshow("Original | Heatmap | Grad-CAM Overlay", combined)
    print("Pencereyi kapatmak için herhangi bir tuşa bas...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()