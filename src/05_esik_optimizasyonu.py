"""
05_esik_optimizasyonu.py
---------------------------

Amaç:
- Fire ve smoke piksel eşiklerini veri temelli grid-search ile optimize etmek
- Accuracy yerine sınıflar arası dengeyi koruyan Macro F1 metriklerini kullanmak
- En iyi eşik değerlerini belirleyerek maskeleme kurallarını iyileştirmek

Çıktılar:
- outputs/esik_grid_sonuclari.csv  (tüm denemeler)
- terminal: en iyi 10 kombinasyon + önerilen eşikler
"""

import os
import numpy as np
import pandas as pd

# sklearn yoksa: pip install scikit-learn
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score

PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = os.path.join(PROJE_DIZINI, "outputs")
CSV_YOLU = os.path.join(OUTPUTS, "veri_analizi_sonuc_gelismis.csv")

df = pd.read_csv(CSV_YOLU)

# Kolon kontrolü
for col in ["fire_piksel", "smoke_piksel", "gercek_etiket"]:
    if col not in df.columns:
        raise ValueError(f"CSV içinde '{col}' yok! Dosya: {CSV_YOLU}")

fire_pixels = df["fire_piksel"].values.astype(np.int64)
smoke_pixels = df["smoke_piksel"].values.astype(np.int64)
true_labels = df["gercek_etiket"].values.astype(str)

LABELS = ["fire", "smoke", "natural"]  # sabit sıra (raporlamada düzen için)

def tahmin_yap(fire_t: int, smoke_t: int) -> np.ndarray:
    """
    Basit eşik temelli tahmin:
      fire_pixels > fire_t   -> fire
      else smoke_pixels > smoke_t -> smoke
      else -> natural
    """
    preds = np.where(
        fire_pixels > fire_t,
        "fire",
        np.where(smoke_pixels > smoke_t, "smoke", "natural")
    )
    return preds.astype(str)

def metrikleri_hesapla(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)

    # sınıf bazlı precision/recall/f1
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )

    out = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }

    # sınıf bazlı metrikleri kolonlara dökelim
    for i, lab in enumerate(LABELS):
        out[f"{lab}_precision"] = float(p[i])
        out[f"{lab}_recall"] = float(r[i])
        out[f"{lab}_f1"] = float(f1[i])
        out[f"{lab}_support"] = int(support[i])

    return out


# ---------------------------
# Grid aralıkları (kaba tarama)
# İstersen sonra daraltırız.
# ---------------------------
fire_range = range(500, 20001, 500)        # 500..20000
smoke_range = range(5000, 50001, 2500)     # 5000..50000

print("Eşik kombinasyonları deneniyor (Macro F1 optimize ediliyor)...\n")

best = None
results = []

for ft in fire_range:
    for st in smoke_range:
        preds = tahmin_yap(ft, st)
        met = metrikleri_hesapla(true_labels, preds)

        row = {
            "FIRE_ESIK": ft,
            "SMOKE_ESIK": st,
            **met
        }
        results.append(row)

        # En iyi kriter: macro_f1
        # eşit macro_f1 durumunda accuracy daha yüksek olanı seç
        if best is None:
            best = row
        else:
            if (row["macro_f1"] > best["macro_f1"]) or (
                row["macro_f1"] == best["macro_f1"] and row["accuracy"] > best["accuracy"]
            ):
                best = row
                print(
                    f"YENİ EN İYİ -> FIRE={ft}, SMOKE={st} | "
                    f"MacroF1={row['macro_f1']:.3f} Acc={row['accuracy']:.3f} "
                    f"(FireR={row['fire_recall']:.3f}, SmokeR={row['smoke_recall']:.3f}, NatR={row['natural_recall']:.3f})"
                )

# Sonuçları kaydet
res_df = pd.DataFrame(results)
out_csv = os.path.join(OUTPUTS, "esik_grid_sonuclari.csv")
res_df.to_csv(out_csv, index=False, encoding="utf-8")
print("\nTüm denemeler kaydedildi:", out_csv)

# En iyi 10'u yazdır
top10 = res_df.sort_values(["macro_f1", "accuracy"], ascending=[False, False]).head(10)

print("\n=== TOP 10 (Macro F1'e göre) ===")
print(
    top10[[
        "FIRE_ESIK", "SMOKE_ESIK",
        "macro_f1", "accuracy", "weighted_f1",
        "fire_recall", "smoke_recall", "natural_recall"
    ]].to_string(index=False, formatters={
        "macro_f1": "{:.3f}".format,
        "accuracy": "{:.3f}".format,
        "weighted_f1": "{:.3f}".format,
        "fire_recall": "{:.3f}".format,
        "smoke_recall": "{:.3f}".format,
        "natural_recall": "{:.3f}".format,
    })
)

print("\n=== ÖNERİLEN EŞİKLER (EN İYİ) ===")
print(f"FIRE_ESIK  : {int(best['FIRE_ESIK'])}")
print(f"SMOKE_ESIK : {int(best['SMOKE_ESIK'])}")
print(f"Macro F1   : {best['macro_f1']:.3f}")
print(f"Accuracy   : {best['accuracy']:.3f}")
print(f"Fire Recall: {best['fire_recall']:.3f}")
print(f"Smoke Rec. : {best['smoke_recall']:.3f}")
print(f"Nat.  Rec. : {best['natural_recall']:.3f}")
