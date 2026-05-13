# ---------------------------------------------------------
# GÖRÜNTÜ İŞLEME İLE DUMAN / YANGIN TESPİT PROJESİ
# ADIM 1: Bir resmi diskten okuyup ekranda göstermek
#
# Bu dosya: main.py
# Amaç:
#   - OpenCV'nin doğru çalıştığını test etmek
#   - VS Code + Python + conda ortamının sorunsuz olduğunu görmek
#   - İleride duman/yangın analizi yapacağımız görüntüleri
#     nasıl okuyacağımızı öğrenmek
# ---------------------------------------------------------

import cv2   # OpenCV kütüphanesini içe aktarıyoruz (görüntü işleme fonksiyonları için)
import os    # Dosya yollarını ve dosya varlığını kontrol etmek için kullanacağız

# --- 1) Kullanacağımız resmin dosya adını tanımlıyoruz -----------------------

# Burada image_path değişkeni, okumak istediğimiz resmin yolunu tutuyor.
# Aynı klasörde olduğumuz için sadece dosya adını yazmamız yeterli.
image_path = "Datacluster Fire and Smoke Sample (9).jpg"  # Proje klasörüne koyduğumuz deneme resmimizin adı

# --- 2) Dosya gerçekten var mı kontrol ediyoruz ------------------------------

# os.path.exists(image_path) -> True (var) veya False (yok) döndürür.
if not os.path.exists(image_path):
    print(f"Uyarı: '{image_path}' isminde bir dosya bulunamadı.")
    print("Lütfen C:\\fire_smoke_detection klasörüne 'test.jpg' isminde bir resim ekleyin.")
else:
    # --- 3) OpenCV ile resmi okuyoruz ----------------------------------------

    # cv2.imread(dosya_yolu):
    #  - Resmi okur ve NumPy dizisi (matris) olarak döndürür.
    #  - Okuma başarısız olursa None döner.
    img = cv2.imread(image_path)

    # Güvenlik kontrolü: Okuma başarısız ise kullanıcıya haber verelim.
    if img is None:
        print("Resim okuma başarısız! Dosya bozuk olabilir veya format desteklenmiyor.")
    else:
        # --- 4) Resmi bir pencerede gösteriyoruz -----------------------------

        # cv2.imshow(pencere_adi, gosterilecek_goruntu)
        # İlk parametre: pencerenin başlığında gözükecek yazı
        # İkinci parametre: ekranda gösterilecek görüntü (bizim img matrisimiz)
        cv2.imshow("Deneme Resmi - Fire/Smoke Projesi", img)

        # --- 5) Pencerenin açık kalma süresi ---------------------------------

        # cv2.waitKey(ms):
        #   - Klavyeden bir tuş basılmasını bekler.
        #   - Parametre milisaniye cinsinden süreyi ifade eder.
        #   - 0 verilirse: "Sonsuza kadar bekle (bir tuşa basılana kadar)."
        cv2.waitKey(0)

        # --- 6) Açık olan tüm OpenCV pencerelerini kapatıyoruz --------------

        # cv2.destroyAllWindows():
        #   - Açık durumda olan tüm imshow pencerelerini kapatır.
        cv2.destroyAllWindows()
