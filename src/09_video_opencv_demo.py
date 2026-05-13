# src/09_video_opencv_demo.py
# python src/09_video_opencv_demo.py "data/video_raw/fire_video/fire_video_(1).avi" --show-overlay --show-mask --loop 
import argparse
import os
import cv2
import numpy as np

#  CNN için
import tensorflow as tf
from collections import deque


def clamp01(x):
    return max(0.0, min(1.0, float(x)))


def apply_roi(mask, frame_shape, top_ratio=0.05, bottom_ratio=0.30):
    h, w = frame_shape[:2]
    y1 = int(h * top_ratio)
    y2 = int(h * (1.0 - bottom_ratio))
    roi = np.zeros((h, w), dtype=np.uint8)
    roi[y1:y2, :] = 255
    return cv2.bitwise_and(mask, roi)


def fire_mask_hsv(frame_bgr):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 120, 120])
    upper_red1 = np.array([12, 255, 255])
    lower_red2 = np.array([165, 120, 120])
    upper_red2 = np.array([179, 255, 255])

    lower_orange = np.array([12, 120, 120])
    upper_orange = np.array([35, 255, 255])

    m1 = cv2.inRange(hsv, lower_red1, upper_red1)
    m2 = cv2.inRange(hsv, lower_red2, upper_red2)
    m3 = cv2.inRange(hsv, lower_orange, upper_orange)

    return cv2.bitwise_or(cv2.bitwise_or(m1, m2), m3)


def smoke_mask_low_chroma(frame_bgr):
    """
    Smoke: griye yakın (renk doygunluğu düşük) + orta parlaklık.
    HSV (low saturation) + LAB (a,b 128'e yakın) birlikte kullanılıyor.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)

    s_mask = cv2.inRange(s, 0, 80)
    v_mask = cv2.inRange(v, 60, 240)
    hsv_smoke = cv2.bitwise_and(s_mask, v_mask)

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)

    a_dev = cv2.absdiff(a, 128)
    b_dev = cv2.absdiff(b, 128)

    a_ok = cv2.inRange(a_dev, 0, 18)
    b_ok = cv2.inRange(b_dev, 0, 18)
    L_ok = cv2.inRange(L, 60, 230)

    lab_smoke = cv2.bitwise_and(cv2.bitwise_and(a_ok, b_ok), L_ok)

    return cv2.bitwise_and(hsv_smoke, lab_smoke)


def postprocess_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.medianBlur(mask, 5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def suppress_edges(frame_bgr, mask):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, None, iterations=1)
    not_edges = cv2.bitwise_not(edges)
    return cv2.bitwise_and(mask, not_edges)


def find_largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0
    c = max(contours, key=cv2.contourArea)
    return c, cv2.contourArea(c)

def color_overlay(frame_bgr, mask, color_bgr=(0, 0, 255), alpha=0.35):
    # Güvenlik: alpha None gelirse bile patlamasın
    if alpha is None:
        alpha = 0.35
    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))

    overlay = frame_bgr.copy()
    color_layer = np.zeros_like(frame_bgr, dtype=np.uint8)
    color_layer[:] = color_bgr

    m = (mask > 0)

    # ✅ Maskede hiç piksel yoksa overlay yapma
    if not np.any(m):
        return overlay

    blended = cv2.addWeighted(frame_bgr, 1 - alpha, color_layer, alpha, 0)

    # sadece maskeli yerlere uygula
    overlay[m] = blended[m]
    return overlay


# --------------------------
#  CNN yardımcıları
# --------------------------
CLASS_NAMES = ["fire", "natural", "smoke"]
CNN_IMG_SIZE = (224, 224)

def cnn_predict(model, frame_bgr):
    # OpenCV BGR -> RGB
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, CNN_IMG_SIZE).astype("float32")
    preds = model.predict(np.expand_dims(img, axis=0), verbose=0)[0]
    cid = int(np.argmax(preds))
    return CLASS_NAMES[cid], float(preds[cid])


def label_color_bgr(label):
    if label == "fire":
        return (0, 0, 255)
    if label == "smoke":
        return (0, 255, 255)
    return (0, 255, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="Video yolu")
    ap.add_argument("--min-area", type=int, default=1200)
    ap.add_argument("--show-mask", action="store_true", help="Binary maskeleri ayrı pencerelerde göster")
    ap.add_argument("--show-overlay", action="store_true", help="Renkli overlay pencerelerini göster")
    ap.add_argument("--alpha", type=float, default=0.35, help="Overlay şeffaflığı (0-1)")
    ap.add_argument("--roi-bottom", type=float, default=0.30)
    ap.add_argument("--roi-top", type=float, default=0.05)
    ap.add_argument("--no-motion", action="store_true")

    ap.add_argument("--loop", action="store_true", help="Video bitince başa sarıp tekrar oynat")
    ap.add_argument("--start-paused", action="store_true", help="Program pause modunda başlasın")

    #  CNN ek ayarları
    ap.add_argument("--no-cnn", action="store_true", help="CNN tahminini kapat")
    ap.add_argument("--cnn-every", type=int, default=3, help="Her N frame'de bir CNN tahmini yap (performans)")
    ap.add_argument("--smooth", type=int, default=7, help="CNN label smoothing pencere boyu (oylama)")
    args = ap.parse_args()

    # Video yolu: göreli verilmişse proje köküne göre de dene
    # (kullanıcı 'data/...' yazarsa ve script src altında çalışırsa yine bulunur ama güvenli olsun)
    if not os.path.exists(args.video):
        # proje kökü + args.video
        PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        alt = os.path.join(PROJE_DIZINI, args.video)
        if os.path.exists(alt):
            args.video = alt
        else:
            raise FileNotFoundError(f"Video bulunamadı: {args.video}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError("Video açılamadı. Codec/format sorunu olabilir.")

    backsub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)

    #  CNN modeli yükle
    cnn_model = None
    PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_YOLU = os.path.join(PROJE_DIZINI, "models", "cnn_fire_smoke_natural.keras")

    if not args.no_cnn:
        if not os.path.exists(MODEL_YOLU):
            raise FileNotFoundError(f"CNN model bulunamadı: {MODEL_YOLU}")
        print("CNN model yükleniyor:", MODEL_YOLU)
        cnn_model = tf.keras.models.load_model(MODEL_YOLU)
        print("CNN model yüklendi.")

    print("\nKontroller:")
    print("  q = çıkış")
    print("  p = pause/devam")
    print("  m = binary mask aç/kapat")
    print("  o = overlay aç/kapat")
    print("  (video bitince) --loop açıksa başa sarar, değilse son karede durur\n")

    paused = args.start_paused
    show_mask = args.show_mask
    show_overlay = args.show_overlay

    last_frame = None
    frame_idx = 0

    # CNN smoothing
    pred_history = deque(maxlen=max(1, args.smooth))
    last_cnn_label = "natural"
    last_cnn_conf = 0.0

    while True:
        if not paused:
            ok, frame = cap.read()

            #  Video bittiğinde kapanmasın
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # başa sar
                    continue
                else:
                    paused = True  # son karede dursun
                    frame = last_frame
                    if frame is None:
                        break

            if frame is None:
                break

            last_frame = frame
            frame_idx += 1

            # Çok büyükse küçült (hız için)
            h, w = frame.shape[:2]
            if w > 1280:
                scale = 1280 / w
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

            # --------------------------
            # OpenCV maskeleri
            # --------------------------
            fire = fire_mask_hsv(frame)
            smoke = smoke_mask_low_chroma(frame)

            smoke = suppress_edges(frame, smoke)

            if args.no_motion:
                motion = np.full((frame.shape[0], frame.shape[1]), 255, dtype=np.uint8)
            else:
                motion = backsub.apply(frame)
                _, motion = cv2.threshold(motion, 200, 255, cv2.THRESH_BINARY)

            fire = postprocess_mask(fire)
            smoke = postprocess_mask(smoke)
            motion = postprocess_mask(motion)

            fire2 = cv2.bitwise_and(fire, motion)
            smoke2 = cv2.bitwise_and(smoke, motion)

            fire2 = apply_roi(fire2, frame.shape, top_ratio=args.roi_top, bottom_ratio=args.roi_bottom)
            smoke2 = apply_roi(smoke2, frame.shape, top_ratio=args.roi_top, bottom_ratio=args.roi_bottom)

            c_fire, area_fire = find_largest_contour(fire2)
            c_smoke, area_smoke = find_largest_contour(smoke2)

            total = frame.shape[0] * frame.shape[1]
            fire_ratio = clamp01(np.count_nonzero(fire2) / max(1, total))
            smoke_ratio = clamp01(np.count_nonzero(smoke2) / max(1, total))

            # --------------------------
            #  CNN tahmini (performans için her N frame)
            # --------------------------
            if cnn_model is not None and args.cnn_every > 0 and (frame_idx % args.cnn_every == 0):
                lbl, conf = cnn_predict(cnn_model, frame)
                pred_history.append(lbl)
                # oylama
                voted = max(set(pred_history), key=pred_history.count) if pred_history else lbl
                last_cnn_label = voted
                last_cnn_conf = conf

            out = frame.copy()

            # --------------------------
            # Kutuları çiz (OpenCV)
            # --------------------------
            if c_fire is not None and area_fire >= args.min_area:
                x, y, ww, hh = cv2.boundingRect(c_fire)
                cv2.rectangle(out, (x, y), (x + ww, y + hh), (0, 0, 255), 2)
                cv2.putText(out, "FIRE area", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            if c_smoke is not None and area_smoke >= args.min_area:
                x, y, ww, hh = cv2.boundingRect(c_smoke)
                cv2.rectangle(out, (x, y), (x + ww, y + hh), (200, 200, 200), 2)
                cv2.putText(out, "SMOKE area", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)

            # --------------------------
            # Bilgi paneli
            # --------------------------
            # CNN satırı
            if cnn_model is None:
                info0 = "CNN: OFF"
                cnn_col = (180, 180, 180)
            else:
                info0 = f"CNN: {last_cnn_label.upper()} ({last_cnn_conf*100:.1f}%)  |  model: cnn_fire_smoke_natural.keras"
                cnn_col = label_color_bgr(last_cnn_label)

            info1 = f"fire_ratio: {fire_ratio*100:.2f}%   smoke_ratio: {smoke_ratio*100:.2f}%"
            info2 = f"area_fire: {int(area_fire)}   area_smoke: {int(area_smoke)}   min_area: {args.min_area}"
            info3 = f"roi_top: {args.roi_top:.2f}   roi_bottom: {args.roi_bottom:.2f}   motion: {'OFF' if args.no_motion else 'ON'}"
            info4 = f"controls: q quit | p pause | m masks | o overlay | loop={'ON' if args.loop else 'OFF'}"

            cv2.rectangle(out, (10, 10), (10 + 980, 140), (0, 0, 0), -1)
            cv2.putText(out, info0, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.68, cnn_col, 2)
            cv2.putText(out, info1, (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(out, info2, (20, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 200), 1)
            cv2.putText(out, info3, (20, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
            cv2.putText(out, info4, (20, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 160, 160), 1)

            cv2.imshow("Fire/Smoke Demo (OpenCV + CNN)", out)

            # --------------------------
            # Overlay pencereleri
            # --------------------------
            if show_overlay:
                fire_overlay = color_overlay(frame, fire2, color_bgr=(0, 0, 255), alpha=args.alpha)
                smoke_overlay = color_overlay(frame, smoke2, color_bgr=(255, 255, 0), alpha=args.alpha)

                both = frame.copy()
                both = color_overlay(both, smoke2, color_bgr=(255, 255, 0), alpha=args.alpha)
                both = color_overlay(both, fire2, color_bgr=(0, 0, 255), alpha=args.alpha)

                cv2.imshow("Overlay - FIRE", fire_overlay)
                cv2.imshow("Overlay - SMOKE", smoke_overlay)
                cv2.imshow("Overlay - BOTH", both)
            else:
                for wn in ["Overlay - FIRE", "Overlay - SMOKE", "Overlay - BOTH"]:
                    try:
                        cv2.destroyWindow(wn)
                    except:
                        pass

            # --------------------------
            # Mask pencereleri
            # --------------------------
            if show_mask:
                cv2.imshow("mask_fire (binary)", fire2)
                cv2.imshow("mask_smoke (binary)", smoke2)
                cv2.imshow("mask_motion", motion)
            else:
                for wn in ["mask_fire (binary)", "mask_smoke (binary)", "mask_motion"]:
                    try:
                        cv2.destroyWindow(wn)
                    except:
                        pass

        #  pause modunda da klavye çalışsın + pencere açık kalsın
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            paused = not paused
        if key == ord("m"):
            show_mask = not show_mask
        if key == ord("o"):
            show_overlay = not show_overlay

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
