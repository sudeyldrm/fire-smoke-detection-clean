import os
import cv2
import numpy as np
import tensorflow as tf
from collections import deque

PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_YOLU = os.path.join(PROJE_DIZINI, "models", "cnn_fire_smoke_natural.keras")

# Video seç
VIDEO_YOLU = os.path.join(PROJE_DIZINI, "smoke_video_(13).avi")
# VIDEO_YOLU = os.path.join(PROJE_DIZINI, "fire_video_(1).avi")

IMG_SIZE = (224, 224)
CLASS_NAMES = ["fire", "natural", "smoke"]

SHOW_EVERY_N_FRAMES = 2
SMOOTH_WINDOW = 7

# Heatmap kutu için ayar
HEATMAP_TH = 0.55       # 0.45-0.65 arası deneyebilirsin
MIN_AREA = 2500         # çok küçük bölgeleri ele

# -----------------------------
# Model yükle
# -----------------------------
print("Model yükleniyor...")
model = tf.keras.models.load_model(MODEL_YOLU)
print("Model yüklendi.")

# -----------------------------
# Base model (MobileNetV2) bul
# -----------------------------
base = None
for layer in model.layers:
    if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
        base = layer
        break

if base is None:
    print("❌ MobileNet base model bulunamadı.")
    raise SystemExit

print("Base model:", base.name)

# MobileNetV2 son conv layer (çoğu modelde Conv_1)
LAST_CONV_NAME = "Conv_1"
try:
    conv_layer = base.get_layer(LAST_CONV_NAME)
except:
    print("❌ Base içinde Conv_1 bulunamadı. Base layer isimlerini kontrol et.")
    raise SystemExit

# Base üzerinde Grad-CAM modeli (graph kopmaz)
grad_base_model = tf.keras.models.Model(
    inputs=base.input,
    outputs=[conv_layer.output, base.output]
)

def make_gradcam_heatmap_base(img_rgb_224):
    """
    img_rgb_224: (224,224,3) float32, 0-255
    """
    x = np.expand_dims(img_rgb_224, axis=0).astype("float32")

    with tf.GradientTape() as tape:
        conv_outputs, features = grad_base_model(x)
        loss = tf.reduce_mean(features)   # base feature aktivasyonu

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]  # (h,w,c)
    heatmap = tf.reduce_sum(pooled_grads * conv_outputs, axis=-1)

    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-6)
    return heatmap.numpy()

def draw_boxes_from_heatmap(display_bgr, heatmap, color=(255, 255, 255)):
    """
    heatmap: 0-1 arası, (h,w). Bunu display boyutuna göre büyütüp eşikler,
    contour ile kutu çizer.
    """
    H, W = display_bgr.shape[:2]

    hm = cv2.resize(heatmap, (W, H))
    hm_u8 = np.uint8(hm * 255)

    _, th = cv2.threshold(hm_u8, int(HEATMAP_TH * 255), 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(display_bgr, (x, y), (x + w, y + h), color, 2)

    return th

# -----------------------------
# Video aç
# -----------------------------
cap = cv2.VideoCapture(VIDEO_YOLU)
if not cap.isOpened():
    print("❌ Video açılamadı:", VIDEO_YOLU)
    raise SystemExit

pred_history = deque(maxlen=SMOOTH_WINDOW)
frame_idx = 0
last_label = "natural"
last_conf = 0.0

while True:
    ret, frame_bgr = cap.read()
    if not ret:
        break

    frame_idx += 1
    display = frame_bgr.copy()

    if frame_idx % SHOW_EVERY_N_FRAMES == 0:
        # BGR->RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # 224 resize
        img_224 = cv2.resize(frame_rgb, IMG_SIZE).astype("float32")

        # --- Tahmin (tam model) ---
        preds = model.predict(np.expand_dims(img_224, axis=0), verbose=0)[0]
        cid = int(np.argmax(preds))
        label = CLASS_NAMES[cid]
        conf = float(preds[cid])

        pred_history.append(label)
        label_voted = max(set(pred_history), key=pred_history.count)

        last_label = label_voted
        last_conf = conf

        # --- Grad-CAM (base) ---
        heatmap = make_gradcam_heatmap_base(img_224)

        # Heatmap overlay
        heatmap_resized = cv2.resize(heatmap, (display.shape[1], display.shape[0]))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        alpha = 0.35
        display = cv2.addWeighted(display, 1 - alpha, heatmap_color, alpha, 0)

        # Kutuları çiz (heatmap eşikle)
        mask = draw_boxes_from_heatmap(display, heatmap, color=(255, 255, 255))

        # İstersen maske penceresi de aç (sunumda etkili)
        cv2.imshow("Heatmap Mask", mask)

    # Yazı ve renk
    text = f"{last_label.upper()} ({last_conf*100:.1f}%)"
    if last_label == "fire":
        txt_color = (0, 0, 255)
    elif last_label == "smoke":
        txt_color = (0, 255, 255)
    else:
        txt_color = (0, 255, 0)

    cv2.putText(display, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, txt_color, 3, cv2.LINE_AA)
    cv2.putText(display, "Grad-CAM + Boxes", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow("Dataset Video Demo - CNN + GradCAM", display)

    if cv2.waitKey(20) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Bitti.")
