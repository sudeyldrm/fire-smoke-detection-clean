\# Outputs Klasörü Açıklaması



Bu klasör, proje sırasında üretilen analiz, grafik, rapor ve model değerlendirme çıktılarını içerir.



Bu klasör fiziksel olarak alt klasörlere bölünmemiştir. Bunun nedeni, Python scriptlerinin çıktı yollarının doğrudan `outputs/` ana klasörüne göre tanımlanmış olmasıdır. Kodların çalışır yapısını bozmamak için mevcut çıktı yapısı korunmuştur.



\---



\## 1. HSV ve Eşik Tabanlı Analiz Çıktıları



Bu çıktılar klasik görüntü işleme aşamasında üretilmiştir.



İlgili dosyalar:



\- `veri\_analizi\_sonuc\_gelismis.csv`

\- `sinif\_dagilimi.png`

\- `fire\_histogram.png`

\- `smoke\_histogram.png`

\- `dogru\_yanlis.png`

\- `confusion\_matrix.csv`

\- `esik\_grid\_sonuclari.csv`



Bu aşamada görüntüler HSV renk uzayına çevrilmiş, fire ve smoke maskeleri oluşturulmuş, piksel sayıları hesaplanmış ve eşik değerlerine göre sınıflandırma yapılmıştır.



\---



\## 2. İlk CNN / MobileNet Tabanlı Model Çıktıları



İlgili dosyalar:



\- `cnn\_egitim\_grafikleri.png`

\- `cnn\_karisiklik\_matrisi.png`



Bu aşamada klasik yöntemden sonra derin öğrenmeye geçilmiş ve CNN tabanlı ilk model eğitilmiştir.



\---



\## 3. Basit CNN Modeli Çıktıları



İlgili dosyalar:



\- `simple\_cnn\_egitim\_grafikleri.png`

\- `simple\_cnn\_karisiklik\_matrisi.png`

\- `simple\_cnn\_classification\_report.txt`

\- `simple\_cnn\_metrics.json`



Bu model, geliştirilmiş SE-CNN modeliyle karşılaştırma yapmak için baseline model olarak kullanılmıştır.



\---



\## 4. Geliştirilmiş SE-CNN Modeli Çıktıları



İlgili dosyalar:



\- `se\_cnn\_egitim\_grafikleri.png`

\- `se\_cnn\_karisiklik\_matrisi.png`

\- `se\_cnn\_classification\_report.txt`

\- `se\_cnn\_metrics.json`



Bu modelde Batch Normalization, Dropout, Data Augmentation, Class Weight ve SE Attention Block kullanılmıştır.



Final değerlendirmede en başarılı model geliştirilmiş SE-CNN modeli olmuştur.



\---



\## 5. Model Karşılaştırma Çıktıları



İlgili dosyalar:



\- `model\_karsilastirma.csv`

\- `model\_karsilastirma\_grafigi.png`



Bu çıktılar, klasik HSV yöntemi, basit CNN ve geliştirilmiş SE-CNN modelinin karşılaştırılması için kullanılmıştır.



\---



\## 6. Grad-CAM Çıktıları



İlgili dosyalar:



\- `gradcam\_fire.png`

\- `gradcam\_smoke.png`

\- `gradcam\_natural.png`

\- `gradcam\_sonuc.png`



Grad-CAM çıktıları, modelin karar verirken görüntünün hangi bölgelerine odaklandığını yorumlamak için kullanılmıştır.



\---



\## Sunumda Kullanılacak En Önemli Çıktılar



Sunum için özellikle şu dosyalar önemlidir:



1\. `sinif\_dagilimi.png`

2\. `se\_cnn\_egitim\_grafikleri.png`

3\. `se\_cnn\_karisiklik\_matrisi.png`

4\. `model\_karsilastirma\_grafigi.png`

5\. `gradcam\_sonuc.png`



Bu çıktılar proje akışını, model başarısını ve modelin açıklanabilirliğini göstermek için yeterlidir.

