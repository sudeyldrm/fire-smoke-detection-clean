# SE-CNN ile Yangın, Duman ve Normal Görüntü Sınıflandırma

Bu proje, derin öğrenme dersi final projesi kapsamında geliştirilmiştir. Amaç, görüntüleri **fire**, **smoke** ve **natural** sınıflarına ayırabilen tek bir derin öğrenme modeli oluşturmaktır.

Projede tek model olarak **SE-CNN**, yani **Squeeze-and-Excitation Convolutional Neural Network** kullanılmıştır. Bu mimari, klasik CNN yapısına **SE Attention Block** eklenmiş geliştirilmiş bir CNN modelidir.

Modelde şu yapılar kullanılmıştır:

- Data Augmentation
- Rescaling / Normalization
- Conv2D
- Batch Normalization
- ReLU aktivasyonu
- MaxPooling
- Dropout
- Global Average Pooling
- Dense katmanları
- SE Attention Block
- Class Weight

---

## Proje Amacı

Yangın ve dumanın erken tespiti güvenlik açısından önemlidir. Bu projede görüntüler üç sınıfa ayrılmıştır:

- fire
- smoke
- natural

Modelin amacı, verilen bir görüntünün yangın, duman veya normal görüntü olup olmadığını tahmin etmektir.

Bu proje yalnızca **görüntü sınıflandırma** problemine odaklanır. Video dosyaları eğitim için kullanılmamıştır; yalnızca demo/test amacıyla tutulmuştur.

---

## Veri Seti

Veri seti `data/merged` klasörü altında üç ana sınıftan oluşmaktadır:

```text
data/merged/
├── fire/
├── smoke/
└── natural/
```

Veri setindeki görüntü sayıları:

| Sınıf | Görüntü Sayısı |
|---|---:|
| fire | 1000 |
| smoke | 1000 |
| natural | 843 |
| Toplam | 2843 |

Natural sınıfının 843 görüntü içermesinin sebebi, kalite kontrol aşamasında bozuk, okunamayan veya sınıfı doğru temsil etmeyen bazı görsellerin veri setinden çıkarılmasıdır.

Bu veri seti tamamen dengeli değildir ancak aşırı dengesiz de değildir. Natural sınıfı diğer sınıflara göre biraz daha az olduğu için eğitim sırasında **class weight** kullanılmıştır. Böylece modelin natural sınıfındaki hataları eğitim sırasında daha fazla dikkate alması sağlanmıştır.

---

## Video Dosyaları Eğitimde Kullanıldı mı?

Hayır.

Bu projede model eğitimi video dosyaları üzerinden yapılmamıştır. Eğitim yalnızca `data/merged` klasöründeki görseller üzerinden yapılmıştır.

Video dosyaları varsa yalnızca şu amaçlarla kullanılabilir:

- eğitilmiş modeli test etmek,
- video/kamera üzerinde demo göstermek,
- gerçek zamanlı senaryo fikrini göstermek.

Bu nedenle video sayısının az olması model eğitimini doğrudan etkilemez.

---

## Kullanılan Model: SE-CNN

Bu projede tek model olarak **SE-CNN** kullanılmıştır.

SE-CNN açılımı:

```text
Squeeze-and-Excitation Convolutional Neural Network
```

Türkçe olarak:

```text
Sıkıştırma ve Uyarım mekanizması eklenmiş Evrişimli Sinir Ağı
```

SE-CNN, klasik CNN mimarisine **Squeeze-and-Excitation Attention Block** eklenmiş halidir.

---

## SE Attention Block Nedir?

SE Attention Block, modelin çıkardığı özellik haritalarında hangi kanalların daha önemli olduğunu öğrenir.

Basit mantık:

```text
Feature map üretilir
↓
Kanal bilgileri özetlenir
↓
Hangi kanalların daha önemli olduğu öğrenilir
↓
Önemli kanallara daha fazla ağırlık verilir
```

Bu projede SE bloğu, modelin yangın ve duman ayrımı için daha ayırt edici özelliklere odaklanmasını sağlamak amacıyla kullanılmıştır.

Örneğin:

- Yangın görüntülerinde alev rengi, parlaklık ve turuncu-kırmızı bölgeler önemli olabilir.
- Duman görüntülerinde gri tonlar, duman dokusu ve bulanıklık önemli olabilir.
- Natural görüntülerde belirgin yangın/duman bölgelerinin olmaması önemlidir.

---

## Veri Ön İşleme Adımları

Bu projede veri ön işleme tek bir adımdan oluşmaz. Birkaç aşamada yapılmıştır.

### 1. Veri seti klasör yapısı hazırlandı

Veriler şu klasörlerde tutulmuştur:

```text
data/merged/fire
data/merged/smoke
data/merged/natural
```

Bu klasör yapısı sayesinde TensorFlow, klasör isimlerinden sınıf etiketlerini otomatik olarak alabilmiştir.

---

### 2. Veri sayımı yapıldı

`src/01_veri_sayimini_kontrol_et.py` dosyası ile her sınıfta kaç görsel olduğu kontrol edilmiştir.

Amaç:

- sınıf dağılımını görmek,
- veri dengesizliği olup olmadığını anlamak,
- rapor ve sunum için veri setini tanımaktır.

---

### 3. Veri kalite kontrolü yapıldı

`src/02_veri_kalite_kontrol.py` dosyası ile görsellerin okunabilir olup olmadığı kontrol edilmiştir.

Kontrol edilen durumlar:

- dosya uzantısı uygun mu,
- görsel bozuk mu,
- TensorFlow görseli okuyabiliyor mu.

---

### 4. Sorunlu görseller ayrıldı

`src/03_sorunlu_gorselleri_tasi.py` dosyası ile bozuk veya okunamayan görseller `data/bad_images` klasörüne taşınmıştır.

Bu adımda kötü görseller silinmek yerine ayrılmıştır. Böylece veri temizleme süreci takip edilebilir hale getirilmiştir.

---

### 5. Görseller 224x224 boyutuna getirildi

Model eğitimi sırasında tüm görseller `224x224` boyutuna getirilmiştir.

Kodda:

```python
IMG_SIZE = (224, 224)
```

kullanılmıştır.

224x224 seçilme sebepleri:

- CNN modelleri sabit boyutlu giriş ister.
- 224x224 görüntü sınıflandırma çalışmalarında sık kullanılan dengeli bir boyuttur.
- Yangın ve duman gibi görsel özellikleri korumak için yeterli detay sağlar.
- Daha büyük boyutlara göre eğitim maliyeti daha düşüktür.

---

### 6. Train-validation ayrımı yapıldı

Veri seti eğitim ve doğrulama olarak ayrılmıştır.

Kodda:

```python
validation_split=0.2
subset="training"
subset="validation"
```

kullanılmıştır.

Bu işlem sonucunda veri yaklaşık olarak:

```text
%80 eğitim
%20 doğrulama
```

şeklinde ayrılmıştır.

Amaç, modelin sadece eğitim verisini ezberleyip ezberlemediğini görmek ve görmediği doğrulama verisi üzerinde başarısını ölçmektir.

---

### 7. Normalizasyon yapıldı

Modelin içinde:

```python
layers.Rescaling(1.0 / 255.0)
```

kullanılmıştır.

Bu işlem, piksel değerlerini `0-255` aralığından `0-1` aralığına dönüştürür.

Amaç:

- modelin daha kararlı öğrenmesini sağlamak,
- büyük piksel değerlerinden kaynaklı dengesizliği azaltmak,
- eğitim sürecini daha sağlıklı hale getirmektir.

---

### 8. Data augmentation uygulandı

Model içinde şu data augmentation işlemleri kullanılmıştır:

```python
RandomFlip("horizontal")
RandomRotation(0.06)
RandomZoom(0.12)
RandomContrast(0.18)
```

Data augmentation, yalnızca natural sınıfını artırmak için değil, tüm eğitim görüntülerinde modelin genelleme başarısını artırmak için uygulanmıştır.

Amaç:

- modelin ezber yapmasını azaltmak,
- farklı açılara ve görüntü koşullarına daha dayanıklı olmasını sağlamak,
- yangın/duman/natural ayrımını daha genellenebilir hale getirmektir.

---

### 9. Class weight kullanıldı

Natural sınıfı fire ve smoke sınıflarına göre biraz daha az olduğu için `class weight` kullanılmıştır.

Class weight mantığı:

```text
Az temsil edilen sınıfa eğitim sırasında daha fazla önem verilir.
```

Bu projede kötü natural görselleri tekrar ekleyerek sınıfları sayısal olarak eşitlemek yerine, veri kalitesi korunmuş ve küçük sınıf dengesizliği class weight ile dengelenmiştir.

---

## Model Parametreleri

### `IMG_SIZE = (224, 224)`

Tüm görsellerin modele girmeden önce getirildiği boyuttur.

CNN modelleri sabit boyutlu giriş beklediği için tüm görseller 224x224 yapılmıştır.

---

### `BATCH_SIZE = 32`

Modelin her eğitim adımında kaç görseli birlikte işleyeceğini belirtir.

Bu projede model her adımda 32 görüntü üzerinden hata hesaplayıp ağırlıklarını günceller.

---

### `SEED = 42`

Rastgele işlemlerin tekrar üretilebilir olmasını sağlar.

Train-validation ayrımı ve shuffle işlemlerinde kullanılmıştır. Böylece kod tekrar çalıştırıldığında veri bölünmesi mümkün olduğunca aynı kalır.

---

### `EPOCHS = 25`

Modelin eğitim veri setini en fazla kaç kez göreceğini belirtir.

Ancak projede **EarlyStopping** kullanıldığı için model gereksiz yere 25 epoch boyunca eğitilmez. Validation loss iyileşmezse eğitim erken durabilir.

---

### Learning Rate

Modelde Adam optimizer kullanılmıştır:

```python
Adam(learning_rate=5e-4)
```

`5e-4`, yani `0.0005`, modelin ağırlıklarını güncellerken ne büyüklükte adım atacağını belirler.

Learning rate çok büyük olursa model dalgalı öğrenebilir. Çok küçük olursa öğrenme çok yavaş olur. Bu projede kontrollü ve dengeli bir değer seçilmiştir.

Ayrıca `ReduceLROnPlateau` kullanılarak validation loss iyileşmediğinde learning rate otomatik olarak azaltılmıştır.

---

## Model Mimarisi

SE-CNN modelinin genel mimarisi:

```text
Input
↓
Data Augmentation
↓
Rescaling / Normalization
↓
Conv2D + Batch Normalization + ReLU
↓
Conv2D + Batch Normalization + ReLU
↓
SE Attention Block
↓
MaxPooling + Dropout
↓
Conv2D + Batch Normalization + ReLU
↓
Conv2D + Batch Normalization + ReLU
↓
SE Attention Block
↓
MaxPooling + Dropout
↓
Conv2D + Batch Normalization + ReLU
↓
Conv2D + Batch Normalization + ReLU
↓
SE Attention Block
↓
MaxPooling + Dropout
↓
Conv2D + Batch Normalization + ReLU
↓
Conv2D + Batch Normalization + ReLU
↓
SE Attention Block
↓
Global Average Pooling
↓
Dense + Batch Normalization + ReLU
↓
Dropout
↓
Dense Softmax
```

---

## Kullanılan Katmanlar ve Amaçları

### Conv2D

Görüntüden kenar, renk geçişi, doku ve şekil gibi özellikleri çıkarır.

---

### Batch Normalization

Eğitim sürecini daha kararlı hale getirir. Katmanlar arasındaki değer dağılımlarını düzenleyerek modelin daha dengeli öğrenmesine yardımcı olur.

---

### ReLU

Modelin doğrusal olmayan ilişkileri öğrenmesini sağlar.

---

### MaxPooling

Özellik haritasının boyutunu küçültür. Böylece işlem maliyeti azalır ve önemli özellikler daha kompakt hale gelir.

---

### Dropout

Overfitting riskini azaltmak için kullanılır. Eğitim sırasında bazı nöronlar rastgele devre dışı bırakılarak modelin belirli özelliklere aşırı bağımlı olması engellenir.

---

### Global Average Pooling

Feature map’i özetleyerek sınıflandırma katmanına daha az parametreyle bilgi aktarır. Flatten yerine kullanılması parametre sayısını azaltabilir ve overfitting riskini düşürebilir.

---

### Dense Softmax

Son sınıflandırma katmanıdır.

Üç sınıf için olasılık üretir:

```text
fire
natural
smoke
```

En yüksek olasılığa sahip sınıf modelin tahmini olur.

---

## Loss Fonksiyonu

Projede loss fonksiyonu olarak:

```python
sparse_categorical_crossentropy
```

kullanılmıştır.

Bunun sebebi, etiketlerin one-hot formatta değil integer formatta olmasıdır.

Bu projede etiketler şu şekilde temsil edilir:

```text
fire    → 0
natural → 1
smoke   → 2
```

One-hot kullanılsaydı etiketler şöyle olurdu:

```text
fire    → [1, 0, 0]
natural → [0, 1, 0]
smoke   → [0, 0, 1]
```

Bu projede `label_mode="int"` kullanıldığı için `sparse_categorical_crossentropy` tercih edilmiştir.

---

## Callback Kullanımı

Eğitim sırasında üç önemli callback kullanılmıştır:

### EarlyStopping

Validation loss iyileşmezse eğitimi durdurur. Overfitting riskini azaltmak için kullanılmıştır.

---

### ModelCheckpoint

En iyi validation accuracy değerine sahip modeli kaydeder.

Kaydedilen en iyi model:

```text
models/se_cnn_best.keras
```

---

### ReduceLROnPlateau

Validation loss iyileşmezse learning rate değerini azaltır. Böylece modelin daha küçük adımlarla öğrenmeye devam etmesi sağlanır.

---

## Model Çıktıları

Eğitim sonunda oluşan model dosyaları:

```text
models/se_cnn_best.keras
models/se_cnn_fire_smoke_natural.keras
```

Oluşan çıktı dosyaları:

```text
outputs/se_cnn_egitim_grafikleri.png
outputs/se_cnn_karisiklik_matrisi.png
outputs/se_cnn_classification_report.txt
outputs/se_cnn_metrics.json
```

---

## Model Sonuçları

Modelin doğrulama başarısı yaklaşık olarak:

```text
Validation Accuracy: 0.8856
```

Confusion matrix sonucuna göre:

| Gerçek / Tahmin | fire | natural | smoke |
|---|---:|---:|---:|
| fire | 176 | 1 | 14 |
| natural | 4 | 148 | 30 |
| smoke | 4 | 12 | 179 |

Toplam doğru tahmin:

```text
176 + 148 + 179 = 503
```

Toplam doğrulama örneği:

```text
568
```

Yaklaşık doğruluk:

```text
503 / 568 = 0.8856
```

---

## Grafiklerin Yorumu

### Accuracy Grafiği

Eğitim doğruluğu genel olarak artmıştır. Doğrulama doğruluğu başlangıçta dalgalı olsa da ilerleyen epochlarda yükselmiş ve eğitim doğruluğuna yakın seviyeye gelmiştir.

Bu durum modelin yalnızca eğitim verisini ezberlemediğini, doğrulama verisinde de başarılı olduğunu gösterir.

---

### Loss Grafiği

Eğitim loss değeri genel olarak azalmıştır. Doğrulama loss başlangıçta yüksek olsa da ilerleyen epochlarda düşmüştür.

Doğrulama loss değerindeki küçük dalgalanmalar, veri setindeki sınıf benzerliklerinden ve görüntü çeşitliliğinden kaynaklanabilir.

---

### Confusion Matrix Yorumu

Fire sınıfında model başarılıdır. 191 fire görüntüsünün 176’sı doğru tahmin edilmiştir.

Smoke sınıfında model başarılıdır. 195 smoke görüntüsünün 179’u doğru tahmin edilmiştir.

En büyük hata natural sınıfında görülmüştür. 30 natural görüntü smoke olarak tahmin edilmiştir. Bunun sebebi bazı natural görüntülerde sis, bulut, gri ton veya duman benzeri görsel yapıların bulunması olabilir.

---

## Grad-CAM Görselleştirme

Modelin kararını daha açıklanabilir hale getirmek için Grad-CAM benzeri ısı haritası kullanılmıştır.

Grad-CAM çıktısı:

```text
outputs/gradcam_sonuc.png
```

Grad-CAM ile modelin görüntüde hangi bölgelere odaklandığı görselleştirilmiştir.

Örnek yorumlar:

- Fire görüntüsünde model alevin bulunduğu bölgeye odaklanabilir.
- Smoke görüntüsünde model dumanın yoğun olduğu bölgeye odaklanabilir.
- Natural görüntüsünde belirgin yangın/duman bölgesi olmadığı için odak daha dağınık olabilir.

Bu adım, modelin yalnızca sonuç üretmediğini; aynı zamanda karar verirken hangi görsel bölgelere odaklandığını yorumlamamızı sağlamıştır.

---

## Proje Dosya Yapısı

```text
fire_smoke_detection_clean/
│
├── data/
│   ├── merged/
│   │   ├── fire/
│   │   ├── smoke/
│   │   └── natural/
│   │
│   ├── bad_images/
│   │   └── sorunlu görseller
│   │
│   └── video_raw/
│       └── GitHub'a eklenmez, sadece local demo/test için kullanılır.
│
├── models/
│   ├── se_cnn_best.keras
│   └── se_cnn_fire_smoke_natural.keras
│
├── outputs/
│   ├── se_cnn_egitim_grafikleri.png
│   ├── se_cnn_karisiklik_matrisi.png
│   ├── se_cnn_classification_report.txt
│   ├── se_cnn_metrics.json
│   └── gradcam_sonuc.png
│
├── src/
│   ├── 01_veri_sayimini_kontrol_et.py
│   ├── 02_veri_kalite_kontrol.py
│   ├── 03_sorunlu_gorselleri_tasi.py
│   ├── 04_se_cnn_egitim.py
│   └── 05_gradcam_se_cnn.py
│
├── README.md
├── SUNUM_NOTLARI.md
├── .gitignore
└── main.py
```

---

## Çalıştırma Adımları

### 1. Veri seti sayısını kontrol etme

```bash
python src/01_veri_sayimini_kontrol_et.py
```

---

### 2. Veri setinde bozuk görsel kontrolü

```bash
python src/02_veri_kalite_kontrol.py
```

---

### 3. Sorunlu görselleri ayırma

```bash
python src/03_sorunlu_gorselleri_tasi.py
```

---

### 4. SE-CNN modelini eğitme

```bash
python src/04_se_cnn_egitim.py
```

---

### 5. Grad-CAM çıktısı alma

```bash
python src/05_gradcam_se_cnn.py "gorsel_yolu.jpg"
```

Örnek:

```bash
python src/05_gradcam_se_cnn.py "data/merged/fire/image_22 (2).jpg"
```

---

## Kullanılan Teknolojiler

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

---

## Sonuç

Bu projede tek model olarak geliştirilmiş **SE-CNN** mimarisi kullanılmıştır.

Model, fire, smoke ve natural sınıflarını ayırt etmek için eğitilmiştir. Eğitim öncesinde veri sayımı ve veri kalite kontrolü yapılmıştır. Natural sınıfındaki küçük dengesizlik, kötü görselleri geri eklemek yerine class weight kullanılarak dengelenmiştir.

Geliştirilmiş mimaride Batch Normalization, Dropout, Data Augmentation, Class Weight ve SE Attention Block kullanılmıştır. Bu yapılar modelin daha kararlı öğrenmesini, overfitting riskinin azalmasını ve önemli özellik kanallarına daha fazla odaklanmasını sağlamıştır.

Eğitim sonucunda model yaklaşık **%88.56 doğrulama doğruluğu** elde etmiştir. Confusion matrix sonucunda modelin fire ve smoke sınıflarında başarılı olduğu, en çok natural sınıfını smoke ile karıştırdığı görülmüştür.

Son olarak Grad-CAM ile modelin karar verirken görüntünün hangi bölgelerine odaklandığı görselleştirilmiştir. Böylece proje yalnızca sınıflandırma yapan bir model değil, aynı zamanda çıktısı yorumlanabilir bir derin öğrenme çalışması haline getirilmiştir.