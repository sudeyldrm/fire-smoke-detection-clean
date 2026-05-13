\# Yangın ve Duman Tespiti Projesi - Sunum Notları



\## 1. Projenin Amacı



Bu projenin amacı, görüntüleri üç sınıfa ayıran bir sistem geliştirmektir:



\- fire

\- smoke

\- natural



Yangın ve dumanın erken tespiti güvenlik açısından önemli olduğu için bu problem seçilmiştir.



\---



\## 2. Veri Seti



Veri seti `data/merged` klasörü altında tutulmuştur.



Sınıf dağılımı:



| Sınıf | Görsel Sayısı |

|---|---:|

| fire | 1000 |

| smoke | 1000 |

| natural | 843 |



Natural sınıfının 843 görüntü içermesinin sebebi, kalite kontrol aşamasında bozuk, düşük kaliteli veya sınıfı doğru temsil etmeyen bazı görsellerin çıkarılmasıdır.



Bu veri seti aşırı dengesiz değildir. Ancak natural sınıfı diğerlerine göre biraz daha az olduğu için sınıf bazlı metrikler ayrıca incelenmiştir.



\---



\## 3. Video Dosyaları Eğitimde Kullanıldı mı?



Hayır. Eğitim video dosyaları üzerinden yapılmamıştır.



CNN eğitimi `data/merged` klasöründeki görseller üzerinden yapılmıştır. Video dosyaları yalnızca eğitilen modeli video/kamera üzerinde test etmek ve demo göstermek için kullanılmıştır.



Bu yüzden video sayısının az olması eğitim performansını doğrudan etkilemez.



\---



\## 4. Neden Önce HSV Yöntemi Denendi?



Projede önce klasik görüntü işleme yaklaşımı denenmiştir.



HSV yöntemiyle:



\- Görüntüler HSV renk uzayına dönüştürüldü.

\- Fire maskesi çıkarıldı.

\- Smoke maskesi çıkarıldı.

\- Maskelerdeki beyaz piksel sayıları hesaplandı.

\- Eşik değerlerine göre fire/smoke/natural kararı verildi.



Bu yöntem temel ve açıklanabilir bir başlangıç sağladı.



Ancak renk ve eşik değerlerine bağlı olduğu için bazı doğal görüntülerde hata yaptı. Örneğin sis, güneş ışığı, parlak alanlar veya bulutlar duman/yangınla karışabildi.



Bu yüzden derin öğrenmeye geçildi.



\---



\## 5. Derin Öğrenmeye Geçince Ne Yapıldı?



Derin öğrenme aşamasında CNN modelleri kullanıldı.



Uygulanan temel adımlar:



1\. Görseller aynı boyuta getirildi.

2\. Piksel değerleri normalize edildi.

3\. Veri train ve validation olarak ayrıldı.

4\. Basit CNN modeli eğitildi.

5\. Geliştirilmiş SE-CNN modeli eğitildi.

6\. Modeller accuracy, precision, recall ve F1-score ile karşılaştırıldı.

7\. Confusion matrix ile sınıf bazlı hatalar analiz edildi.

8\. Grad-CAM ile modelin hangi bölgelere odaklandığı görselleştirildi.



\---



\## 6. Basit CNN Neden Kullanıldı?



Basit CNN modeli, geliştirilmiş modelle karşılaştırma yapmak için baseline olarak kullanıldı.



Baseline model, projenin başlangıç seviyesindeki derin öğrenme başarısını gösterir.



Daha sonra SE-CNN modeli ile bu başarının artırılıp artırılamadığı analiz edildi.



\---



\## 7. SE-CNN Neden Kullanıldı?



SE-CNN modelinde SE Attention Block kullanılmıştır.



SE Attention Block, feature map içerisindeki önemli kanallara daha fazla ağırlık verir. Böylece model yangın ve dumanı ayırt etmede daha önemli görsel özelliklere odaklanabilir.



Bu modelde ayrıca:



\- Batch Normalization

\- Dropout

\- Data Augmentation

\- Class Weight



kullanılmıştır.



Bu yapılar modelin daha kararlı öğrenmesini, overfitting riskinin azalmasını ve az temsil edilen sınıfların daha dengeli öğrenilmesini hedefler.



\---



\## 8. Model Sonuçları Nasıl Yorumlanır?



Projede üç yaklaşım karşılaştırılmıştır:



| Model | Accuracy | Macro F1 | Fire Recall | Smoke Recall |

|---|---:|---:|---:|---:|

| Klasik HSV + Eşik | 0.5174 | 0.4622 | 0.5750 | 0.8200 |

| Simple CNN | 0.7958 | 0.7981 | 0.7801 | 0.7026 |

| Improved SE-CNN | 0.8856 | 0.8860 | 0.9215 | 0.9179 |



En başarılı model Improved SE-CNN olmuştur.



Özellikle smoke recall değerinin 0.7026'dan 0.9179'a yükselmesi, geliştirilmiş modelin duman sınıfını daha iyi öğrendiğini gösterir.



\---



\## 9. Accuracy Tek Başına Yeterli mi?



Hayır.



Bu yüzden sadece accuracy değil, şu metrikler de kullanılmıştır:



\- Precision

\- Recall

\- F1-score

\- Confusion Matrix



Confusion matrix sayesinde modelin hangi sınıfı hangi sınıfla karıştırdığı görülmüştür.



\---



\## 10. Grad-CAM Neden Kullanıldı?



Grad-CAM, modelin karar verirken görüntünün hangi bölgesine odaklandığını göstermek için kullanılmıştır.



Bu sayede modelin gerçekten yangın veya duman bölgesine mi baktığı yorumlanabilir.



Sunumda şöyle açıklanabilir:



Model sadece tahmin sonucu üretmedi. Grad-CAM ile kararını görsel olarak yorumlamamızı sağladı.



\---



\## 11. Dosya Yapısı Neden Tamamen Değiştirilmedi?



Kodlarda model ve output yolları doğrudan `models/` ve `outputs/` klasörlerine göre tanımlandığı için bu klasörler fiziksel olarak bölünmemiştir.



Ama README ve açıklama dosyalarıyla hangi dosyanın hangi aşamaya ait olduğu belgelenmiştir.



Bu kararın sebebi çalışan kodu bozmadan projeyi düzenli ve açıklanabilir hale getirmektir.



\---



\## 12. Hocadan Gelebilecek Sorular



\### Soru: Veri seti dengesiz mi?



Tamamen dengeli değil ama aşırı dengesiz de değil. Fire ve smoke sınıfları 1000'er görsel, natural sınıfı ise kalite kontrol sonrası 843 görsel içeriyor.



\### Soru: Natural neden az?



Çünkü kötü, bozuk veya sınıfı doğru temsil etmeyen natural görseller çıkarıldı. Veri kalitesi, veri sayısı kadar önemlidir.



\### Soru: Videolar eğitimde kullanıldı mı?



Hayır. Eğitim görseller üzerinden yapıldı. Videolar sadece test ve demo için kullanıldı.



\### Soru: Neden HSV yöntemi yeterli olmadı?



Çünkü HSV yöntemi renk ve eşik değerlerine bağlıdır. Doğal görüntülerdeki sis, parlaklık veya bulut gibi bölgeler dumanla karışabilir.



\### Soru: Neden CNN kullandınız?



Çünkü CNN görüntülerdeki renk, doku, kenar ve şekil gibi özellikleri veriden öğrenebilir. Bu nedenle kural tabanlı yönteme göre daha esnektir.



\### Soru: SE Attention Block ne işe yaradı?



Modelin önemli özellik kanallarına daha fazla odaklanmasını sağladı. Bu da özellikle yangın ve duman ayrımında performansı artırdı.



\### Soru: Class weight neden kullanıldı?



Natural sınıfı diğerlerinden biraz daha az olduğu için eğitim sırasında sınıflar arasındaki küçük dengesizliği azaltmak amacıyla kullanıldı.



\### Soru: Dropout neden kullanıldı?



Overfitting riskini azaltmak için kullanıldı.



\### Soru: Batch Normalization neden kullanıldı?



Eğitimi daha kararlı hale getirmek ve öğrenme sürecini iyileştirmek için kullanıldı.



\### Soru: Grad-CAM neden önemli?



Modelin karar verirken hangi görüntü bölgelerine odaklandığını gösterir. Bu da modelin daha açıklanabilir olmasını sağlar.

