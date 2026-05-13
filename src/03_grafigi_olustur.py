"""
03_grafigi_olustur.py

Bu dosya veri_analizi_sonuc.csv dosyasını okuyarak:

- Sınıf dağılım grafiği
- Fire piksel histogramı
- Smoke piksel histogramı
- Doğru/Yanlış tahmin grafiği

oluşturur ve outputs klasörüne kaydeder.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_YOLU = os.path.join(PROJE_DIZINI, "outputs", "veri_analizi_sonuc_gelismis.csv")

KAYIT_KLASORU = os.path.join(PROJE_DIZINI, "outputs")

df = pd.read_csv(CSV_YOLU)

# 1) Sınıf dağılımı
plt.figure(figsize=(6,4))
df["gercek_etiket"].value_counts().plot(kind="bar")
plt.title("Sınıf Dağılımı")
plt.xlabel("Sınıf")
plt.ylabel("Görüntü Sayısı")
plt.tight_layout()
plt.savefig(os.path.join(KAYIT_KLASORU, "sinif_dagilimi.png"))
plt.show()

# 2) Fire piksel histogramı
plt.figure(figsize=(7,4))
plt.hist(df[df["gercek_etiket"]=="fire"]["fire_piksel"], bins=40)
plt.title("Fire Piksel Dağılımı")
plt.xlabel("Beyaz piksel")
plt.ylabel("Adet")
plt.tight_layout()
plt.savefig(os.path.join(KAYIT_KLASORU, "fire_histogram.png"))
plt.show()

# 3) Smoke piksel histogramı
plt.figure(figsize=(7,4))
plt.hist(df[df["gercek_etiket"]=="smoke"]["smoke_piksel"], bins=40)
plt.title("Smoke Piksel Dağılımı")
plt.xlabel("Beyaz piksel")
plt.ylabel("Adet")
plt.tight_layout()
plt.savefig(os.path.join(KAYIT_KLASORU, "smoke_histogram.png"))
plt.show()

# 4) Doğru - Yanlış tahmin grafiği
dogru = (df["gercek_etiket"] == df["tahmin"]).sum()
yanlis = len(df) - dogru

plt.figure(figsize=(4,4))
plt.bar(["Doğru", "Yanlış"], [dogru, yanlis])
plt.title("Tahmin Başarı Durumu")
plt.tight_layout()
plt.savefig(os.path.join(KAYIT_KLASORU, "dogru_yanlis.png"))
plt.show()


# Sayısal sonuç

dogru = (df["gercek_etiket"] == df["tahmin"]).sum()
yanlis = len(df) - dogru
accuracy = dogru / len(df)

print(f"Doğru sayısı : {dogru}")
print(f"Yanlış sayısı: {yanlis}")
print(f"Doğruluk oranı: {accuracy:.3f}")
