# Geliştirilmiş CNN Mimarisi ile Yangın, Duman ve Normal Görüntü Sınıflandırma

Bu proje, derin öğrenme dersi final projesi kapsamında geliştirilmiştir. Amaç, görüntüleri **fire**, **smoke** ve **natural** sınıflarına ayırabilen bir görüntü sınıflandırma modeli oluşturmaktır.

Projede önce klasik görüntü işleme yöntemleri denenmiş, ardından derin öğrenme tabanlı CNN modelleri geliştirilmiştir. Son aşamada ise Batch Normalization, Dropout ve SE Attention Block içeren geliştirilmiş bir CNN mimarisi kullanılmıştır.

---

## Proje Amacı

Yangın ve dumanın erken tespiti güvenlik açısından önemlidir. Bu projede görüntüler üç sınıfa ayrılmıştır:

- fire
- smoke
- natural

Modelin amacı, verilen bir görüntünün yangın, duman veya normal görüntü olup olmadığını tahmin etmektir.

---

## Veri Seti

Veri seti `data/merged` klasörü altında üç ana sınıftan oluşmaktadır:

```text
data/merged/
├── fire/
├── smoke/
└── natural/

Veri setindeki görüntü sayıları:

Sınıf	Görüntü Sayısı
fire	1000
smoke	1000
natural	843
Toplam	2843

Natural sınıfının 843 görüntü içermesinin sebebi, kalite kontrol aşamasında bozuk, okunamayan veya sınıfı doğru temsil etmeyen bazı görsellerin veri setinden çıkarılmasıdır.

Bu projede CNN eğitimi video dosyaları üzerinden değil, data/merged klasöründeki görseller üzerinden yapılmıştır. Video dosyaları yalnızca eğitilen modeli video/kamera üzerinde test etmek ve demo göstermek için kullanılmıştır.

Kullanılan Yöntemler

Projede üç farklı yaklaşım karşılaştırılmıştır:

Klasik HSV + eşik tabanlı görüntü işleme yöntemi
Basit CNN modeli
Geliştirilmiş SE-CNN modeli
1. Klasik Görüntü İşleme Yaklaşımı

İlk aşamada HSV renk uzayı kullanılarak yangın ve duman maskeleri çıkarılmıştır.

Bu yaklaşımda şu adımlar uygulanmıştır:

Görseller OpenCV ile okunmuştur.
Görüntüler BGR renk uzayından HSV renk uzayına dönüştürülmüştür.
Fire maskesi çıkarılmıştır.
Smoke maskesi çıkarılmıştır.
Fire ve smoke piksel sayıları hesaplanmıştır.
Belirlenen eşik değerlerine göre sınıflandırma yapılmıştır.
Confusion matrix ve performans metrikleri hesaplanmıştır.

Bu yöntem klasik görüntü işleme açısından temel bir yaklaşım sağlamıştır. Ancak yöntem renk ve eşik değerlerine bağlı olduğu için bazı doğal görüntülerde hatalar oluşmuştur. Örneğin güneş ışığı, sis, parlak alanlar veya bulutlu görüntüler duman/yangın ile karışabilmiştir.

Bu nedenle daha sonra derin öğrenme tabanlı CNN modellerine geçilmiştir.

2. Basit CNN Modeli

Klasik yöntemin sınırlı kalması nedeniyle ikinci aşamada temel bir CNN modeli eğitilmiştir.

Basit CNN modeli, geliştirilmiş model için karşılaştırma amacıyla baseline olarak kullanılmıştır.

Basit CNN mimarisi genel olarak şu yapılardan oluşmaktadır:

Input
↓
Rescaling
↓
Data Augmentation
↓
Conv2D + MaxPooling
↓
Conv2D + MaxPooling
↓
Conv2D + MaxPooling
↓
GlobalAveragePooling
↓
Dropout
↓
Dense Softmax

CNN eğitiminde görüntüler aynı boyuta getirilmiş, piksel değerleri normalize edilmiş ve veri train/validation olarak ayrılmıştır.

3. Geliştirilmiş SE-CNN Modeli

Final proje kapsamında asıl katkı olarak basit CNN mimarisi geliştirilmiştir.

Geliştirilmiş modelde kullanılan yapılar:

Data Augmentation
Rescaling / Normalization
Conv2D
Batch Normalization
ReLU aktivasyonu
MaxPooling
Dropout
Global Average Pooling
Dense katmanları
SE Attention Block
Class Weight

SE Attention Block, modelin feature map içerisindeki önemli kanallara daha fazla ağırlık vermesini sağlar. Böylece model yangın ve duman ayrımı için daha ayırt edici özelliklere odaklanabilir.

Geliştirilmiş modelin genel mimarisi:

Input
↓
Rescaling
↓
Data Augmentation
↓
Conv + BatchNorm + ReLU
↓
SE Attention Block
↓
MaxPooling + Dropout
↓
Conv + BatchNorm + ReLU
↓
SE Attention Block
↓
MaxPooling + Dropout
↓
GlobalAveragePooling
↓
Dense + BatchNorm + ReLU
↓
Dropout
↓
Dense Softmax
Ön İşleme

Derin öğrenme aşamasında uygulanan temel ön işleme adımları şunlardır:

Görseller aynı boyuta getirilmiştir.
Piksel değerleri 0-255 aralığından 0-1 aralığına normalize edilmiştir.
Veri train ve validation olarak ayrılmıştır.
Data augmentation ile modelin farklı görüntü koşullarına daha dayanıklı olması hedeflenmiştir.
Sınıflar arasındaki küçük dengesizliği azaltmak için class weight kullanılmıştır.
Model Sonuçları
Model	Accuracy	Macro F1	Fire Recall	Smoke Recall
Klasik HSV + Eşik	0.5174	0.4622	0.5750	0.8200
Simple CNN	0.7958	0.7981	0.7801	0.7026
Improved SE-CNN	0.8856	0.8860	0.9215	0.9179

Sonuçlara göre geliştirilmiş SE-CNN modeli en başarılı model olmuştur.

Basit CNN modeli yaklaşık %79.58 doğruluk değerine ulaşırken, geliştirilmiş SE-CNN modeli yaklaşık %88.56 doğruluk değerine ulaşmıştır.

Özellikle smoke recall değerinin 0.7026’dan 0.9179’a yükselmesi, geliştirilen mimarinin duman sınıfını daha başarılı ayırt ettiğini göstermektedir.

Grad-CAM Görselleştirme

Modelin kararını daha açıklanabilir hale getirmek için Grad-CAM benzeri ısı haritası kullanılmıştır.

Grad-CAM çıktıları sayesinde modelin görüntüde hangi bölgelere odaklandığı görselleştirilmiştir.

Örnek yorumlar:

Fire görüntüsünde model alevin bulunduğu bölgeye odaklanmıştır.
Smoke görüntüsünde model dumanın yoğun olduğu bölgeye odaklanmıştır.
Natural görüntüsünde belirgin yangın/duman bölgesi olmadığı için ısı haritası daha dağınık oluşmuştur.

Bu adım, modelin yalnızca sonuç üretmediğini; aynı zamanda karar verirken hangi görsel bölgelere odaklandığını yorumlamamızı sağlamıştır.

Proje Dosya Yapısı
fire_smoke_detection_clean/
│
├── data/
│   ├── merged/
│   │   ├── fire/
│   │   ├── smoke/
│   │   └── natural/
│   │
│   └── video_raw/
│       └── GitHub'a eklenmez, sadece local demo/test için kullanılır.
│
├── models/
│   ├── simple_cnn_fire_smoke_natural.keras
│   ├── simple_cnn_best.keras
│   ├── se_cnn_fire_smoke_natural.keras
│   └── se_cnn_best.keras
│
├── outputs/
│   ├── model_karsilastirma_grafigi.png
│   ├── simple_cnn_egitim_grafikleri.png
│   ├── simple_cnn_karisiklik_matrisi.png
│   ├── se_cnn_egitim_grafikleri.png
│   ├── se_cnn_karisiklik_matrisi.png
│   ├── gradcam_fire.png
│   ├── gradcam_smoke.png
│   └── gradcam_natural.png
│
├── src/
│   ├── 01_veri_sayimini_kontrol_et.py
│   ├── 02_gorsel_maske_analizi_yap.py
│   ├── 03_grafigi_olustur.py
│   ├── 04_esik_analizi_ve_karmasiklik.py
│   ├── 05_esik_optimizasyonu.py
│   ├── 12_basit_cnn_egitim.py
│   ├── 13_gelistirilmis_se_cnn_egitim.py
│   ├── 14_model_karsilastirma.py
│   └── 15_gradcam_se_cnn.py
│
├── README.md
├── .gitignore
└── main.py
Çalıştırma Adımları
1. Veri seti sayısını kontrol etme
python src/01_veri_sayimini_kontrol_et.py
2. Veri setinde bozuk görsel kontrolü
python src/99_veri_kontrol.py
3. Basit CNN eğitimi
python src/12_basit_cnn_egitim.py
4. Geliştirilmiş SE-CNN eğitimi
python src/13_gelistirilmis_se_cnn_egitim.py
5. Model karşılaştırma tablosu oluşturma
python src/14_model_karsilastirma.py
6. Grad-CAM çıktısı alma
python src/15_gradcam_se_cnn.py "gorsel_yolu.jpg"

Örnek:

python src/15_gradcam_se_cnn.py "data/merged/fire/image_22 (2).jpg"
Kullanılan Teknolojiler
Python
TensorFlow / Keras
OpenCV
NumPy
Pandas
Matplotlib
Scikit-learn
Sonuç

Bu projede klasik görüntü işleme yaklaşımı, basit CNN modeli ve geliştirilmiş SE-CNN modeli karşılaştırılmıştır.

Elde edilen sonuçlara göre en başarılı model geliştirilmiş SE-CNN modeli olmuştur.

Geliştirilmiş mimaride Batch Normalization, Dropout, Data Augmentation, Class Weight ve SE Attention Block kullanılmıştır. Bu eklemeler modelin daha kararlı öğrenmesini sağlamış ve özellikle yangın/duman sınıflarında recall değerlerini artırmıştır.

Sonuç olarak proje; veri analizi, klasik görüntü işleme, derin öğrenme modeli geliştirme, model karşılaştırması, performans analizi ve Grad-CAM ile açıklanabilirlik adımlarını içeren bütüncül bir derin öğrenme çalışması haline getirilmiştir.