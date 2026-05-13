"""
14_model_karsilastirma.py
-------------------------

Amaç:
- Klasik HSV/eşik yöntemi, Basit CNN ve Geliştirilmiş SE-CNN sonuçlarını karşılaştırmak.
- Model sonuçlarını tablo ve grafik olarak outputs klasörüne kaydetmek.

Çıktılar:
- outputs/model_karsilastirma.csv
- outputs/model_karsilastirma_grafigi.png
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score
)


# -------------------------------------------------
# 1) Yol tanımları
# -------------------------------------------------
PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_DIZINI = os.path.join(PROJE_DIZINI, "outputs")

os.makedirs(OUTPUTS_DIZINI, exist_ok=True)

CLASS_NAMES = ["fire", "natural", "smoke"]


# -------------------------------------------------
# 2) JSON metrik okuma
# -------------------------------------------------
def oku_json_metrics(json_path):
    if not os.path.exists(json_path):
        print(f"Uyarı: Dosya bulunamadı -> {json_path}")
        return None

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return {
        "Model": data.get("model_name", os.path.basename(json_path)),
        "Accuracy": data.get("accuracy"),
        "Macro Precision": data.get("macro_precision"),
        "Macro Recall": data.get("macro_recall"),
        "Macro F1": data.get("macro_f1"),
        "Weighted F1": data.get("weighted_f1"),
        "Fire Recall": data.get("per_class", {}).get("fire", {}).get("recall"),
        "Natural Recall": data.get("per_class", {}).get("natural", {}).get("recall"),
        "Smoke Recall": data.get("per_class", {}).get("smoke", {}).get("recall"),
    }


# -------------------------------------------------
# 3) Klasik HSV yönteminin metriklerini hesaplama
# -------------------------------------------------
def klasik_hsv_metrikleri():
    csv_path = os.path.join(OUTPUTS_DIZINI, "veri_analizi_sonuc_gelismis.csv")

    if not os.path.exists(csv_path):
        print("Klasik HSV CSV bulunamadı, bu yöntem karşılaştırmaya eklenmeyecek.")
        return None

    df = pd.read_csv(csv_path)

    if "gercek_etiket" not in df.columns or "tahmin" not in df.columns:
        print("CSV içinde gerekli kolonlar yok: gercek_etiket, tahmin")
        return None

    y_true = df["gercek_etiket"].astype(str)
    y_pred = df["tahmin"].astype(str)

    accuracy = accuracy_score(y_true, y_pred)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        average="weighted",
        zero_division=0
    )

    p, r, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        zero_division=0
    )

    return {
        "Model": "Klasik HSV + Eşik",
        "Accuracy": float(accuracy),
        "Macro Precision": float(macro_precision),
        "Macro Recall": float(macro_recall),
        "Macro F1": float(macro_f1),
        "Weighted F1": float(weighted_f1),
        "Fire Recall": float(r[0]),
        "Natural Recall": float(r[1]),
        "Smoke Recall": float(r[2]),
    }


# -------------------------------------------------
# 4) Sonuçları toplama
# -------------------------------------------------
sonuclar = []

hsv = klasik_hsv_metrikleri()
if hsv:
    sonuclar.append(hsv)

simple_json = os.path.join(OUTPUTS_DIZINI, "simple_cnn_metrics.json")
se_json = os.path.join(OUTPUTS_DIZINI, "se_cnn_metrics.json")

simple_metrics = oku_json_metrics(simple_json)
se_metrics = oku_json_metrics(se_json)

if simple_metrics:
    sonuclar.append(simple_metrics)

if se_metrics:
    sonuclar.append(se_metrics)

if not sonuclar:
    raise RuntimeError("Karşılaştırma için hiç metrik bulunamadı.")

df = pd.DataFrame(sonuclar)

# Sayıları 4 basamak gösterelim
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

print("\n=== MODEL KARŞILAŞTIRMA TABLOSU ===")
print(df.to_string(index=False))


# -------------------------------------------------
# 5) CSV olarak kaydetme
# -------------------------------------------------
csv_out = os.path.join(OUTPUTS_DIZINI, "model_karsilastirma.csv")
df.to_csv(csv_out, index=False, encoding="utf-8-sig")

print("\nKarşılaştırma CSV kaydedildi:", csv_out)


# -------------------------------------------------
# 6) Grafik oluşturma
# -------------------------------------------------
grafik_df = df.set_index("Model")[["Accuracy", "Macro F1", "Fire Recall", "Smoke Recall"]]

ax = grafik_df.plot(kind="bar", figsize=(10, 5))

plt.title("Model Karşılaştırması")
plt.ylabel("Skor")
plt.ylim(0, 1)
plt.xticks(rotation=20, ha="right")
plt.legend(loc="lower right")
plt.tight_layout()

grafik_out = os.path.join(OUTPUTS_DIZINI, "model_karsilastirma_grafigi.png")
plt.savefig(grafik_out)
plt.close()

print("Karşılaştırma grafiği kaydedildi:", grafik_out)

print("\nModel karşılaştırma işlemi tamamlandı.")