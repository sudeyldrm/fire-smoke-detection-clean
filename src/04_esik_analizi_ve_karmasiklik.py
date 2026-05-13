"""
04_esik_analizi_ve_karmasiklik.py
---------------------------------
Gelişmiş maskeleme kurallarıyla üretilen
veri_analizi_sonuc_gelismis.csv dosyasını okuyup:

- Confusion matrix yazar + CSV olarak kaydeder
- Toplam doğruluk (accuracy) hesaplar
- Sınıf bazında accuracy gösterir
- Precision / Recall / F1-score (her sınıf için) hesaplar
- Macro / Weighted F1 özetlerini verir
- En çok karışan sınıf çiftlerini listeler
"""

import os
import pandas as pd

PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = os.path.join(PROJE_DIZINI, "outputs")

CSV_YOLU = os.path.join(OUTPUTS, "veri_analizi_sonuc_gelismis.csv")
df = pd.read_csv(CSV_YOLU)

# Güvenlik: sadece beklenen kolonlar yoksa uyar
for col in ["gercek_etiket", "tahmin"]:
    if col not in df.columns:
        raise ValueError(f"CSV içinde '{col}' kolonu yok! Dosya: {CSV_YOLU}")

labels = sorted(set(df["gercek_etiket"].unique()).union(set(df["tahmin"].unique())))

print("=== Karışıklık Matrisi (Confusion Matrix) ===")
cm = pd.crosstab(df["gercek_etiket"], df["tahmin"], rownames=["Gerçek"], colnames=["Tahmin"]).reindex(
    index=labels, columns=labels, fill_value=0
)
print(cm)
print()

# Confusion matrix'i kaydet
cm_csv = os.path.join(OUTPUTS, "confusion_matrix.csv")
cm.to_csv(cm_csv, encoding="utf-8")
print("Confusion matrix kaydedildi:", cm_csv)
print()

# Toplam doğruluk
dogru = (df["gercek_etiket"] == df["tahmin"]).sum()
toplam = len(df)
accuracy = dogru / toplam if toplam else 0.0
print(f"Toplam doğruluk (Accuracy): {accuracy:.3f}  ({dogru} / {toplam})")
print()

# Sınıf bazında accuracy (gerçek sınıfa göre)
print("=== Sınıf Bazında Doğruluklar (Class Accuracy) ===")
for label in labels:
    alt_df = df[df["gercek_etiket"] == label]
    if len(alt_df) == 0:
        print(f"{label:8} -> veri yok")
        continue
    dogru_sinif = (alt_df["tahmin"] == label).sum()
    acc_sinif = dogru_sinif / len(alt_df)
    print(f"{label:8} -> doğruluk: {acc_sinif:.3f}  ({dogru_sinif} / {len(alt_df)})")
print()

# Precision / Recall / F1
# Precision(label) = TP / (TP + FP)
# Recall(label)    = TP / (TP + FN)
# F1               = 2 * P * R / (P + R)
print("=== Precision / Recall / F1 (Sınıf Bazında) ===")

rows = []
for label in labels:
    TP = int(cm.loc[label, label])
    FP = int(cm[label].sum() - TP)         # bu label tahmin edilmiş ama gerçek değil
    FN = int(cm.loc[label].sum() - TP)     # gerçek label ama başka tahmin edilmiş

    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall    = TP / (TP + FN) if (TP + FN) else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    support = int(cm.loc[label].sum())  # gerçek label sayısı (kaç örnek var)

    rows.append({
        "label": label,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support
    })

metrics_df = pd.DataFrame(rows)
print(metrics_df.to_string(index=False, formatters={
    "precision": "{:.3f}".format,
    "recall": "{:.3f}".format,
    "f1": "{:.3f}".format
}))
print()

# Macro / Weighted özetleri
macro_f1 = metrics_df["f1"].mean() if len(metrics_df) else 0.0
weighted_f1 = (
    (metrics_df["f1"] * metrics_df["support"]).sum() / metrics_df["support"].sum()
    if metrics_df["support"].sum() else 0.0
)

print(f"Macro F1   : {macro_f1:.3f}")
print(f"Weighted F1: {weighted_f1:.3f}")
print()

# En çok karışan çiftler (gerçek != tahmin)
print("=== En çok karışan sınıf çiftleri (Top 10) ===")
pairs = []
for g in labels:
    for t in labels:
        if g == t:
            continue
        count = int(cm.loc[g, t])
        if count > 0:
            pairs.append((count, g, t))

pairs.sort(reverse=True)
for count, g, t in pairs[:10]:
    print(f"{g} -> {t}: {count}")
