\# src Klasörü Detaylı Açıklama Notları



Bu klasör, yangın-duman tespiti projesindeki tüm Python scriptlerini içerir.



Proje akışı sadece tek bir model eğitmekten ibaret değildir. Önce veri seti kontrol edilmiş, ardından klasik görüntü işleme yöntemi denenmiş, bu yöntemin başarısı ölçülmüş, daha sonra CNN tabanlı derin öğrenme modelleri geliştirilmiş ve finalde model karşılaştırması ile açıklanabilirlik çalışması yapılmıştır.



Genel akış:



```text

Veri sayımı

↓

Veri kalite kontrolü

↓

HSV tabanlı klasik görüntü işleme

↓

Eşik tabanlı sınıflandırma

↓

Confusion matrix ve metrik analizi

↓

Eşik optimizasyonu

↓

İlk CNN / Transfer Learning denemesi

↓

Basit CNN baseline modeli

↓

Geliştirilmiş SE-CNN modeli

↓

Model karşılaştırması

↓

Grad-CAM açıklanabilirlik

↓

Görsel / video / kamera demo

01\_veri\_sayimini\_kontrol\_et.py



Bu dosya veri setindeki görsel sayılarını kontrol etmek için kullanıldı.



Ne yaptık?



data/merged klasörü altındaki sınıfları gezdik ve her sınıfta kaç adet görsel olduğunu saydık.



Kontrol edilen temel sınıflar:



fire

smoke

natural



Projede kullandığımız veri dağılımı:



Sınıf	Görsel Sayısı

fire	1000

smoke	1000

natural	843

Neden yaptık?



Derin öğrenme projelerinde model eğitiminden önce veri dağılımını bilmek gerekir. Çünkü sınıflar arasında ciddi dengesizlik varsa model çoğunluk sınıfına eğilim gösterebilir.



Bu projede fire ve smoke sınıfları 1000'er görsel içerirken, natural sınıfı 843 görsel içermektedir. Bu durum aşırı dengesizlik değildir ancak natural sınıfının biraz daha az olduğu bilinerek değerlendirme yapılmıştır.



Sunumda nasıl anlatılır?



İlk olarak veri setindeki sınıf dağılımını kontrol ettik. Fire ve smoke sınıflarında 1000'er görsel, natural sınıfında ise 843 görsel olduğunu gördük. Natural sınıfının daha az olmasının sebebi kalite kontrol sonrası kötü görsellerin çıkarılmasıdır.



99\_veri\_kontrol.py



Bu dosya veri setindeki görsellerin okunabilir olup olmadığını kontrol eder.



Ne yaptık?



data/merged klasörü içindeki tüm görseller tek tek gezildi. Görsellerin uzantıları kontrol edildi ve TensorFlow ile gerçekten okunup okunamadıkları test edildi.



Kontrol edilen durumlar:



Dosya uzantısı geçerli mi?

Görsel dosyası bozuk mu?

TensorFlow görseli decode edebiliyor mu?

Neden yaptık?



Model eğitiminde bozuk veya okunamayan görseller hata verebilir. Bu yüzden eğitimden önce veri kalitesini kontrol etmek gerekir.



Sunumda nasıl anlatılır?



Eğitimden önce veri kalite kontrolü yaptık. Bozuk, okunamayan veya uygun formatta olmayan görselleri tespit ettik. Çünkü derin öğrenmede veri sayısı kadar veri kalitesi de önemlidir.



98\_sorunlu\_tasi.py



Bu dosya sorunlu görselleri ayrı bir klasöre taşımak için kullanıldı.



Ne yaptık?



Okunamayan veya geçersiz uzantıya sahip görseller data/bad\_images klasörüne taşındı.



Neden yaptık?



Sorunlu görselleri doğrudan silmek yerine ayrı bir klasöre almak daha güvenlidir. Böylece hangi görsellerin veri setinden çıkarıldığı takip edilebilir.



Sunumda nasıl anlatılır?



Kötü görselleri direkt silmedik, ayrı bir klasöre taşıdık. Böylece veri temizleme sürecini takip edilebilir hale getirdik.



02\_gorsel\_maske\_analizi\_yap.py



Bu dosya klasik görüntü işleme aşamasını temsil eder.



Ne yaptık?



Fire, smoke ve natural klasörlerindeki tüm görseller OpenCV ile okundu. Görseller BGR renk uzayından HSV renk uzayına çevrildi. Daha sonra yangın ve duman için maske çıkarıldı.



Uygulanan işlemler:



Görsel OpenCV ile okundu.

Görsel BGR'den HSV'ye çevrildi.

Yangın için kırmızı/turuncu/sarı tonlarını yakalayan fire maskesi oluşturuldu.

Duman için düşük doygunluk ve orta/yüksek parlaklık özelliklerini kullanan smoke maskesi oluşturuldu.

Maskelerdeki beyaz piksel sayıları hesaplandı.

Fire ve smoke piksel sayısına göre karar verildi.

Sonuçlar CSV dosyasına kaydedildi.



Çıktı:



outputs/veri\_analizi\_sonuc\_gelismis.csv

Neden HSV kullandık?



RGB/BGR renk uzayında renk, parlaklık ve doygunluk birlikte temsil edilir. HSV'de ise:



Hue: renk tonu

Saturation: doygunluk

Value: parlaklık



ayrı ayrı ele alınır.



Yangın ve duman renk/parlaklık temelli olaylar olduğu için HSV renk uzayı klasik görüntü işleme için daha uygundur.



Neden maske kullandık?



Maske, görüntüde ilgilendiğimiz bölgeyi beyaz, diğer bölgeleri siyah yapar. Böylece görüntüde yangın veya duman olabilecek piksel sayısını hesaplayabiliriz.



Neden eşik kullandık?



Klasik yöntem öğrenme yapmaz. Bu yüzden karar vermek için belirli eşikler gerekir.



Örneğin:



fire piksel sayısı yüksekse → fire

smoke piksel sayısı yüksekse → smoke

ikisi de düşükse → natural

Bu yöntemin eksisi neydi?



HSV yöntemi renk ve eşiklere bağlıdır. Bu yüzden bazı doğal görüntülerde hata yapabilir.



Örneğin:



güneş ışığı

sis

parlak bulut

beyaz/gri alanlar

turuncu ışık



yangın veya duman gibi algılanabilir.



Sunumda nasıl anlatılır?



İlk aşamada klasik görüntü işleme yöntemi olarak HSV tabanlı maskeleme kullandık. Fire ve smoke maskeleri çıkarıp beyaz piksel sayılarına göre karar verdik. Ancak bu yöntem renk ve eşiklere bağlı olduğu için doğal görüntülerde hata yapabiliyordu. Bu nedenle daha sonra CNN tabanlı derin öğrenme modeline geçtik.



03\_grafigi\_olustur.py



Bu dosya HSV analizinden sonra grafik üretmek için kullanıldı.



Ne yaptık?



veri\_analizi\_sonuc\_gelismis.csv dosyasını okuduk ve çeşitli grafikler oluşturduk.



Üretilen grafikler:



sınıf dağılımı grafiği

fire piksel histogramı

smoke piksel histogramı

doğru/yanlış tahmin grafiği



Çıktılar:



outputs/sinif\_dagilimi.png

outputs/fire\_histogram.png

outputs/smoke\_histogram.png

outputs/dogru\_yanlis.png

Neden yaptık?



Sadece sayısal sonuç görmek yeterli değildir. Grafikler sayesinde veri dağılımı ve HSV yönteminin hangi sınıflarda zorlandığı daha anlaşılır hale gelir.



Sunumda nasıl anlatılır?



HSV analizinden sonra sonuçları grafikleştirdik. Böylece sınıf dağılımını, fire/smoke piksel dağılımlarını ve doğru-yanlış tahmin oranlarını görsel olarak inceledik.



04\_esik\_analizi\_ve\_karmasiklik.py



Bu dosya HSV/eşik tabanlı yöntemin performansını ölçmek için kullanıldı.



Ne yaptık?



CSV dosyasındaki gerçek etiket ve tahmin etiketlerini karşılaştırdık.



Hesaplanan metrikler:



Confusion Matrix

Accuracy

Precision

Recall

F1-score

Macro F1

Weighted F1



Ayrıca en çok karışan sınıf çiftleri listelendi.



Neden yaptık?



Accuracy tek başına yeterli değildir. Modelin hangi sınıfı hangi sınıfla karıştırdığını görmek için confusion matrix gerekir.



Örneğin:



fire görüntüsü smoke tahmin edilmiş mi?

smoke görüntüsü natural tahmin edilmiş mi?

natural görüntü fire ile karışmış mı?



bunları confusion matrix ile görebiliriz.



Sunumda nasıl anlatılır?



HSV yöntemini sadece doğruluk oranı ile değerlendirmedik. Confusion matrix, precision, recall ve F1-score değerlerine baktık. Böylece yöntemin hangi sınıflarda hata yaptığını analiz ettik.



05\_esik\_optimizasyonu.py



Bu dosya fire ve smoke eşiklerini iyileştirmek için kullanıldı.



Ne yaptık?



Farklı fire ve smoke eşik değerleri grid-search mantığıyla denendi. Her eşik kombinasyonu için performans metrikleri hesaplandı.



Optimize edilen temel metrik:



Macro F1



Çıktı:



outputs/esik\_grid\_sonuclari.csv

Neden accuracy yerine Macro F1 kullandık?



Accuracy genel doğru oranını verir. Ancak sınıflar arasında hata dağılımını yeterince iyi göstermez.



Macro F1 ise her sınıfın F1 skorunu ayrı ayrı dikkate alır ve ortalamasını alır. Bu yüzden sınıflar arası dengeyi daha iyi gösterir.



Sunumda nasıl anlatılır?



Eşik değerlerini rastgele seçmek yerine veri temelli olarak grid-search yaptık. En iyi eşikleri belirlerken sadece accuracy'ye değil, sınıflar arasındaki dengeyi daha iyi gösteren Macro F1 skoruna baktık.


dosya yapım bu şekilde 

Yapıştırılan markdown.md

Dosya

güncelle ver

çok uzun bir şey açıldı ve sonu gelmiyor

komutu nasıl yazıcam

Yapıştırılan metin.txt

Belge

Yapıştırılan metin.txt

Belge

Thought for 7s



Tamam. Şu ana kadar projeyi bozmadan çok doğru ilerledik. Şimdi sana net şekilde özetleyeyim.



Şu ana kadar ne yaptık?

1\. Projenin temiz kopyasını aldık



Orijinal projeyi bozmamak için yeni klasör oluşturduk:



fire\_smoke\_detection\_clean



Bu çok doğruydu. Çünkü artık düzenlemeleri çalışan ana projede değil, güvenli kopyada yapıyoruz.



2\. GitHub’a yeni repo bağladık



Yeni repo:



https://github.com/sudeyldrm/fire-smoke-detection-clean



İlk yedeği GitHub’a gönderdik.



Bu sayede proje artık kayıtta.



3\. .gitignore dosyasını düzelttik



Başta yanlışlıkla şunlar ignore ediliyordu:



data/

models/

outputs/

\*.keras



Bunları kaldırdık. Çünkü bizim için önemli dosyalar:



data/merged/

models/

outputs/



GitHub’a gitmeli.



Ama büyük video dosyaları GitHub’a gitmemeli. O yüzden şunları ignore ettik:



data/video\_raw/

\*.avi

\*.mp4

\*.mov



Bu doğru bir derin öğrenme proje pratiği.



4\. Ana klasörü temizledik



Ana klasörde duran eski deneme dosyalarını ve örnek görselleri taşıdık.



Örneğin:



step3\_color\_mask.py

step4\_fire\_detection\_video.py

step5\_fire\_smoke\_detection\_video.py

step6\_fire\_smoke\_morph\_video.py

step7\_decision\_fire\_smoke.py



bunları arşive aldık.



Bu şunu gösteriyor:



Eski denemeleri silmedik, ama ana proje akışından ayırdık.



Bu da hocaya karşı güzel bir açıklama olur.



5\. Modelleri ve outputs klasörünü taşımama kararı aldık



Bunu özellikle doğru yaptık.



Çünkü kodların içinde şu yollar sabit kullanılıyor:



models/cnn\_fire\_smoke\_natural.keras

models/se\_cnn\_fire\_smoke\_natural.keras

outputs/se\_cnn\_egitim\_grafikleri.png

outputs/model\_karsilastirma.csv



Eğer modelleri veya çıktıları alt klasörlere taşısaydık kodlar bozulabilirdi.



Bu yüzden kararımız şu oldu:



models/  → fiziksel olarak korunacak

outputs/ → fiziksel olarak korunacak



Ama açıklama dosyalarıyla neyin ne olduğunu belgeleyeceğiz.



6\. outputs/README.md ve SUNUM\_NOTLARI.md ekledik



Bu çok önemli.



Artık projede sadece kod yok, aynı zamanda:



outputs/README.md

SUNUM\_NOTLARI.md



ile şu soruların cevabı var:



Hangi çıktı ne işe yarıyor?

HSV çıktıları hangileri?

Basit CNN çıktıları hangileri?

SE-CNN çıktıları hangileri?

Grad-CAM çıktıları neyi gösteriyor?

Sunumda hangi sorular gelebilir?

Şu an proje ne durumda?



Şu anda proje şu hale geldi:



fire\_smoke\_detection\_clean/

│

├── data/

│   ├── merged/          → Eğitim görselleri

│   ├── demo\_samples/    → Örnek görseller

│   └── video\_raw/       → Büyük video dosyaları, GitHub’a gitmiyor

│

├── models/              → Eğitilmiş model dosyaları

│

├── outputs/             → Grafikler, raporlar, metrikler, Grad-CAM çıktıları

│

├── src/                 → Ana Python kodları

│

├── archive\_old/         → Eski deneme dosyaları

│

├── README.md

├── SUNUM\_NOTLARI.md

├── .gitignore

└── main.py



Bu yapı artık eskiye göre çok daha düzenli.



Şimdi ne yapmamız gerekiyor?



Bundan sonra 4 önemli işimiz kaldı.



1\. Önce Git durumunu kontrol edeceğiz



Eğer outputs/README.md ve SUNUM\_NOTLARI.md için commit atmadıysan önce bunu yapalım.



Terminalde çalıştır:



git status



Eğer değişiklik görünüyorsa:



git add .

git commit -m "Çıktı dosyaları ve sunum notları belgelendi"

git push



Eğer şu çıkıyorsa:



nothing to commit, working tree clean



tamamdır, bir sonraki adıma geçebiliriz.



2\. Şimdi src klasörünü belgeleyeceğiz



Sıradaki en mantıklı adım şu:



src/README.md



oluşturmak.



Çünkü hoca “hangi dosya ne yapıyor?” diye sorarsa, bizim net cevabımız olacak.



Mesela şöyle açıklayacağız:



01\_veri\_sayimini\_kontrol\_et.py       → sınıf sayılarını kontrol eder

02\_gorsel\_maske\_analizi\_yap.py       → HSV maske analizi yapar

03\_grafigi\_olustur.py                → veri dağılımı ve histogram grafikleri üretir

04\_esik\_analizi\_ve\_karmasiklik.py    → confusion matrix ve metrikleri hesaplar

05\_esik\_optimizasyonu.py             → en iyi eşik değerlerini arar

12\_basit\_cnn\_egitim.py               → baseline CNN modelini eğitir

13\_gelistirilmis\_se\_cnn\_egitim.py    → geliştirilmiş SE-CNN modelini eğitir

14\_model\_karsilastirma.py            → modelleri karşılaştırır

15\_gradcam\_se\_cnn.py                 → Grad-CAM çıktısı üretir



Bu dosya sunum için çok işe yarar.



3\. Sonra models/README.md oluşturacağız



Çünkü models klasöründe birden fazla model var.



Bunları açıklamamız lazım:



simple\_cnn\_best.keras

simple\_cnn\_fire\_smoke\_natural.keras

cnn\_fire\_smoke\_natural.keras

best\_cnn.keras

se\_cnn\_best.keras

se\_cnn\_fire\_smoke\_natural.keras



Hocaya şunu diyebilmelisin:



simple\_cnn\_\* dosyaları basit CNN modeline aittir.

cnn\_\* dosyaları ilk CNN / MobileNet tabanlı denemeye aittir.

se\_cnn\_\* dosyaları geliştirilmiş SE-CNN modeline aittir.

Final değerlendirmede en başarılı model SE-CNN olduğu için sunumda asıl model olarak onu anlatıyorum.



4\. Son olarak çalıştırma sırası dosyası hazırlayacağız



Bence bir tane de şu dosyayı ekleyelim:



RUN\_ORDER.md



İçinde projeyi hangi sırayla çalıştıracağımız olacak:



1\. python src/01\_veri\_sayimini\_kontrol\_et.py

2\. python src/99\_veri\_kontrol.py

3\. python src/02\_gorsel\_maske\_analizi\_yap.py

4\. python src/03\_grafigi\_olustur.py

5\. python src/04\_esik\_analizi\_ve\_karmasiklik.py

6\. python src/05\_esik\_optimizasyonu.py

7\. python src/12\_basit\_cnn\_egitim.py

8\. python src/13\_gelistirilmis\_se\_cnn\_egitim.py

9\. python src/14\_model\_karsilastirma.py

10\. python src/15\_gradcam\_se\_cnn.py



Bu dosya çok önemli. Çünkü sunumda proje akışı böyle anlatılır.



Bundan sonraki net planımız



Şimdi sırayla şunları yapacağız:



1\. git status kontrolü

2\. src/README.md oluşturma

3\. models/README.md oluşturma

4\. RUN\_ORDER.md oluşturma

5\. README.md dosyasını son proje yapısına göre güncelleme

6\. GitHub’a commit atma

7\. Sonra sunum anlatımına geçme



Yani artık kodu yeniden yazmıyoruz. Projeyi savunulabilir hale getiriyoruz.



Şu an senden istediğim ilk komut



Terminalde şunu çalıştır:



git status



Çıktıyı bana at. Ona göre ya commit atacağız ya da direkt src/README.md oluşturmaya geçeceğiz.



Microsoft Windows \[Version 10.0.26200.8246]

(c) Microsoft Corporation. Tüm hakları saklıdır.



C:\\Users\\HP\\Desktop\\fire\_smoke\_detection\_clean>notepad outputs\\README.md



C:\\Users\\HP\\Desktop\\fire\_smoke\_detection\_clean>notepad SUNUM\_NOTLARI.md



C:\\Users\\HP\\Desktop\\fire\_smoke\_detection\_clean>git status

On branch main

Your branch is up to date with 'origin/main'.



Untracked files:

&#x20; (use "git add <file>..." to include in what will be committed)

&#x20;       SUNUM\_NOTLARI.md

&#x20;       outputs/README.md



nothing added to commit but untracked files present (use "git add" to track)



C:\\Users\\HP\\Desktop\\fire\_smoke\_detection\_clean>git add outputs\\README.md SUNUM\_NOTLARI.md



C:\\Users\\HP\\Desktop\\fire\_smoke\_detection\_clean>git commit -m "Çıktı dosyaları ve sunum notları belgelendi"

\[main dae8b71] Çıktı dosyaları ve sunum notları belgelendi

&#x20;2 files changed, 604 insertions(+)

&#x20;create mode 100644 SUNUM\_NOTLARI.md

&#x20;create mode 100644 outputs/README.md



C:\\Users\\HP\\Desktop\\fire\_smoke\_detection\_clean>git push

Enumerating objects: 7, done.

Counting objects: 100% (7/7), done.

Delta compression using up to 8 threads

Compressing objects: 100% (5/5), done.

Writing objects: 100% (5/5), 4.17 KiB | 4.17 MiB/s, done.

Total 5 (delta 2), reused 0 (delta 0), pack-reused 0 (from 0)

remote: Resolving deltas: 100% (2/2), completed with 2 local objects.

To https://github.com/sudeyldrm/fire-smoke-detection-clean.git

&#x20;  71fffb8..dae8b71  main -> main



C:\\Users\\HP\\Desktop\\fire\_smoke\_detection\_clean>git status

On branch main

Your branch is up to date with 'origin/main'.



nothing to commit, working tree clean



C:\\Users\\HP\\Desktop\\fire\_smoke\_detection\_clean>

Thought for a couple of seconds



Süper, bu aşama başarıyla tamamlandı. Şu an durum çok iyi:



SUNUM\_NOTLARI.md eklendi

outputs/README.md eklendi

Commit atıldı

GitHub’a pushlandı

Working tree clean



Yani artık şu commit de GitHub’da kayıtlı:



Çıktı dosyaları ve sunum notları belgelendi



Şimdi sıradaki doğru adım:



1\. src/README.md oluşturacağız



Bu dosya çok önemli olacak. Çünkü src klasöründe çok fazla .py dosyası var. Hocanın gözünde şu soruya cevap verecek:



Hangi Python dosyası ne işe yarıyor?



Ayrıca sen sunumda proje akışını anlatırken bu dosyayı temel alabilirsin.



Komut



Terminalde şunu çalıştır:



notepad src\\README.md



Açılan dosyaya aşağıdaki içeriği yapıştır:



\# src Klasörü Açıklaması



Bu klasör, yangın-duman tespiti projesinde kullanılan Python scriptlerini içerir.



Dosyalar proje akışına göre numaralandırılmıştır. Böylece veri analizi, klasik görüntü işleme, derin öğrenme modeli eğitimi, model karşılaştırması ve açıklanabilirlik adımları sıralı şekilde takip edilebilir.



\---



\## 1. Veri Kontrol Aşaması



\### `01\_veri\_sayimini\_kontrol\_et.py`



Bu dosya veri setindeki sınıf sayılarını kontrol eder.



Kontrol edilen sınıflar:



\- fire

\- smoke

\- natural



Bu adımın amacı, veri setindeki sınıf dağılımını görmek ve veri dengesizliği olup olmadığını anlamaktır.



Projede veri dağılımı şu şekildedir:



| Sınıf | Görsel Sayısı |

|---|---:|

| fire | 1000 |

| smoke | 1000 |

| natural | 843 |



Natural sınıfının daha az olmasının sebebi, kalite kontrol aşamasında bozuk veya sınıfı doğru temsil etmeyen görsellerin çıkarılmasıdır.



\---



\### `99\_veri\_kontrol.py`



Bu dosya veri setindeki görsellerin okunabilir olup olmadığını kontrol eder.



Amaç:



\- Bozuk görselleri tespit etmek

\- Okunamayan dosyaları ayırmak

\- Eğitim öncesinde veri kalitesini artırmak



Derin öğrenme projelerinde veri kalitesi model başarısını doğrudan etkilediği için bu adım önemlidir.



\---



\## 2. Klasik Görüntü İşleme Aşaması



\### `02\_gorsel\_maske\_analizi\_yap.py`



Bu dosya OpenCV kullanarak HSV tabanlı yangın ve duman analizi yapar.



Uygulanan işlemler:



1\. Görseller okunur.

2\. Görüntüler BGR renk uzayından HSV renk uzayına çevrilir.

3\. Yangın için renk maskesi oluşturulur.

4\. Duman için renk/parlaklık maskesi oluşturulur.

5\. Fire ve smoke piksel sayıları hesaplanır.

6\. Sonuçlar CSV dosyasına kaydedilir.



Çıktı dosyası:



```text

outputs/veri\_analizi\_sonuc\_gelismis.csv



Bu yöntem klasik görüntü işleme yaklaşımıdır. Model öğrenme yapmaz; belirlenen renk ve eşik kurallarına göre karar verir.



03\_grafigi\_olustur.py



Bu dosya HSV analizinden elde edilen sonuçları grafikleştirir.



Üretilen çıktılar:



sinif\_dagilimi.png

fire\_histogram.png

smoke\_histogram.png

dogru\_yanlis.png



Bu grafikler veri dağılımını ve HSV yönteminin başarısını görselleştirmek için kullanılır.



04\_esik\_analizi\_ve\_karmasiklik.py



Bu dosya HSV/eşik tabanlı yöntemin performansını analiz eder.



Kullanılan metrikler:



Confusion Matrix

Accuracy

Precision

Recall

F1-score



Bu adımda modelin hangi sınıfları karıştırdığı incelenir.



05\_esik\_optimizasyonu.py



Bu dosya farklı fire ve smoke eşik değerlerini deneyerek en uygun eşik kombinasyonunu arar.



Amaç:



Yangın eşiğini iyileştirmek

Duman eşiğini iyileştirmek

Macro F1 ve accuracy değerlerini artırmak



Bu adım, klasik yöntem için iyileştirme denemesidir.



3\. Derin Öğrenme Aşaması

06\_cnn\_egitim.py



Bu dosya ilk CNN tabanlı modeli eğitir.



Bu aşamada klasik görüntü işleme yönteminden derin öğrenmeye geçilmiştir.



Temel işlemler:



Görseller yüklenir.

Görseller aynı boyuta getirilir.

Veri train/validation olarak ayrılır.

CNN tabanlı model eğitilir.

Eğitim grafikleri oluşturulur.

Confusion matrix çıkarılır.

Model dosyası kaydedilir.



Çıktılar:



models/best\_cnn.keras

models/cnn\_fire\_smoke\_natural.keras

outputs/cnn\_egitim\_grafikleri.png

outputs/cnn\_karisiklik\_matrisi.png

12\_basit\_cnn\_egitim.py



Bu dosya basit CNN modelini eğitir.



Bu model, geliştirilmiş SE-CNN modeliyle karşılaştırma yapmak için baseline olarak kullanılmıştır.



Baseline modelin amacı:



Temel CNN başarısını görmek

Geliştirilmiş modelin gerçekten daha iyi olup olmadığını karşılaştırmak



Çıktılar:



models/simple\_cnn\_best.keras

models/simple\_cnn\_fire\_smoke\_natural.keras

outputs/simple\_cnn\_egitim\_grafikleri.png

outputs/simple\_cnn\_karisiklik\_matrisi.png

outputs/simple\_cnn\_classification\_report.txt

outputs/simple\_cnn\_metrics.json

13\_gelistirilmis\_se\_cnn\_egitim.py



Bu dosya geliştirilmiş SE-CNN modelini eğitir.



Projede final model olarak en önemli dosyalardan biridir.



Kullanılan yapılar:



Data Augmentation

Normalization / Rescaling

Conv2D

Batch Normalization

ReLU

MaxPooling

Dropout

Global Average Pooling

Dense katmanları

SE Attention Block

Class Weight



Bu modelin amacı, basit CNN modeline göre daha güçlü ve daha kararlı bir sınıflandırma modeli elde etmektir.



Çıktılar:



models/se\_cnn\_best.keras

models/se\_cnn\_fire\_smoke\_natural.keras

outputs/se\_cnn\_egitim\_grafikleri.png

outputs/se\_cnn\_karisiklik\_matrisi.png

outputs/se\_cnn\_classification\_report.txt

outputs/se\_cnn\_metrics.json

4\. Model Karşılaştırma Aşaması

14\_model\_karsilastirma.py



Bu dosya üç farklı yaklaşımı karşılaştırır:



Klasik HSV + eşik yöntemi

Basit CNN

Geliştirilmiş SE-CNN



Karşılaştırılan metrikler:



Accuracy

Macro F1

Fire Recall

Smoke Recall



Çıktılar:



outputs/model\_karsilastirma.csv

outputs/model\_karsilastirma\_grafigi.png



Sonuçlara göre geliştirilmiş SE-CNN modeli en başarılı model olmuştur.



5\. Açıklanabilirlik Aşaması

15\_gradcam\_se\_cnn.py



Bu dosya Grad-CAM benzeri ısı haritası üretir.



Amaç:



Modelin hangi görüntü bölgelerine odaklandığını görmek

Model kararını daha açıklanabilir hale getirmek

Yangın/duman bölgesine gerçekten bakıp bakmadığını yorumlamak



Çıktı:



outputs/gradcam\_sonuc.png



Grad-CAM, modelin sadece tahmin sonucu üretmediğini; kararını görsel olarak yorumlamaya da imkân verdiğini gösterir.



6\. Demo ve Test Dosyaları

07\_cnn\_tek\_gorsel\_test.py



Eğitilmiş CNN modelini tek bir görsel üzerinde test eder.



08\_cnn\_opencv\_gorsel.py



OpenCV ile görsel okuyup model tahminini görsel üzerinde gösterir.



09\_video\_opencv\_demo.py



Video dosyası üzerinde frame frame tahmin yapar.



Video dosyaları eğitimde kullanılmaz. Sadece eğitilmiş modelin demo/test aşamasında kullanılır.



10\_canli\_video\_demo.py



Kamera görüntüsü üzerinden canlı tahmin yapar.



Amaç, modeli gerçek zamanlı senaryoya daha yakın şekilde test etmektir.



7\. Yardımcı / Arşiv Dosyaları

98\_sorunlu\_tasi.py



Sorunlu veya bozuk görselleri ayırmak için kullanılmış yardımcı script dosyasıdır.



Genel Proje Akışı



Proje genel olarak şu sırayla ilerlemiştir:



Veri sayımı

↓

Veri kalite kontrolü

↓

HSV maske analizi

↓

Eşik tabanlı sınıflandırma

↓

Confusion matrix ve metrik analizi

↓

Eşik optimizasyonu

↓

Basit CNN eğitimi

↓

Geliştirilmiş SE-CNN eğitimi

↓

Model karşılaştırma

↓

Grad-CAM açıklanabilirlik

↓

Görsel/video/kamera demosu



Bu sıra, klasik görüntü işlemeden derin öğrenmeye geçişi ve modelin aşama aşama geliştirilmesini göstermektedir.





Kaydet ve kapat.



\---



\# 2. Commit atalım



Sonra terminalde şunları çalıştır:



```cmd

git add src\\README.md

git commit -m "Kaynak kod dosyalarının görevleri belgelendi"

git push



Bu commit’in anlamı şu olacak:



src klasöründeki dosyaların hangi aşamada ne işe yaradığı açıklandı. Böylece proje akışı hem geliştirici hem de sunum için daha anlaşılır hale getirildi.



Bunu yaptıktan sonra sıradaki adımda models/README.md oluşturacağız.



10\_canli\_video\_demo.py

Python

11\_video\_dosya\_demo.py

Python

12\_basit\_cnn\_egitim.py

Python

13\_gelistirilmis\_se\_cnn\_egitim.py

Python

14\_model\_karsilastirma.py

Python

15\_gradcam\_se\_cnn.py

Python

98\_sorunlu\_tasi.py

Python

99\_veri\_kontrol.py

Python

01\_veri\_sayimini\_kontrol\_et.py

Python

02\_gorsel\_maske\_analizi\_yap.py

Python

03\_grafigi\_olustur.py

Python

04\_esik\_analizi\_ve\_karmasiklik.py

Python

05\_esik\_optimizasyonu.py

Python

06\_cnn\_egitim.py

Python

07\_cnn\_tek\_gorsel\_test.py

Python

08\_cnn\_opencv\_gorsel.py

Python

09\_video\_opencv\_demo.py

Python

src klasörü için bir nootpad açacaksan dosyalarda neler yaptığımızı detaylı açıklayarak not alalım 

Thought for 23s



Evet, src/README.md dosyasını sadece “hangi dosya ne yapıyor” diye kısa yazmayalım. Hocaya anlatırken kullanabileceğin detaylı teknik not gibi hazırlayalım.



Kodlarda gördüğümüz akış şu: önce veri sayımı ve veri kalite kontrolü var; sonra HSV maske analizi, grafik, confusion matrix ve eşik optimizasyonu geliyor; ardından basit CNN, geliştirilmiş SE-CNN, model karşılaştırma, Grad-CAM ve video/kamera demo dosyaları var. Özellikle 02\_gorsel\_maske\_analizi\_yap.py HSV maskeleri ve eşik kararlarını kullanıyor; 13\_gelistirilmis\_se\_cnn\_egitim.py ise BatchNorm, Dropout, Class Weight, Data Augmentation ve SE Attention Block içeren final modeli temsil ediyor.



Şimdi terminalde şunu aç:



notepad src\\README.md



Açılan dosyaya şunu yapıştır:



\# src Klasörü Detaylı Açıklama Notları



Bu klasör, yangın-duman tespiti projesindeki tüm Python scriptlerini içerir.



Proje akışı sadece tek bir model eğitmekten ibaret değildir. Önce veri seti kontrol edilmiş, ardından klasik görüntü işleme yöntemi denenmiş, bu yöntemin başarısı ölçülmüş, daha sonra CNN tabanlı derin öğrenme modelleri geliştirilmiş ve finalde model karşılaştırması ile açıklanabilirlik çalışması yapılmıştır.



Genel akış:



```text

Veri sayımı

↓

Veri kalite kontrolü

↓

HSV tabanlı klasik görüntü işleme

↓

Eşik tabanlı sınıflandırma

↓

Confusion matrix ve metrik analizi

↓

Eşik optimizasyonu

↓

İlk CNN / Transfer Learning denemesi

↓

Basit CNN baseline modeli

↓

Geliştirilmiş SE-CNN modeli

↓

Model karşılaştırması

↓

Grad-CAM açıklanabilirlik

↓

Görsel / video / kamera demo

01\_veri\_sayimini\_kontrol\_et.py



Bu dosya veri setindeki görsel sayılarını kontrol etmek için kullanıldı.



Ne yaptık?



data/merged klasörü altındaki sınıfları gezdik ve her sınıfta kaç adet görsel olduğunu saydık.



Kontrol edilen temel sınıflar:



fire

smoke

natural



Projede kullandığımız veri dağılımı:



Sınıf	Görsel Sayısı

fire	1000

smoke	1000

natural	843

Neden yaptık?



Derin öğrenme projelerinde model eğitiminden önce veri dağılımını bilmek gerekir. Çünkü sınıflar arasında ciddi dengesizlik varsa model çoğunluk sınıfına eğilim gösterebilir.



Bu projede fire ve smoke sınıfları 1000'er görsel içerirken, natural sınıfı 843 görsel içermektedir. Bu durum aşırı dengesizlik değildir ancak natural sınıfının biraz daha az olduğu bilinerek değerlendirme yapılmıştır.



Sunumda nasıl anlatılır?



İlk olarak veri setindeki sınıf dağılımını kontrol ettik. Fire ve smoke sınıflarında 1000'er görsel, natural sınıfında ise 843 görsel olduğunu gördük. Natural sınıfının daha az olmasının sebebi kalite kontrol sonrası kötü görsellerin çıkarılmasıdır.



99\_veri\_kontrol.py



Bu dosya veri setindeki görsellerin okunabilir olup olmadığını kontrol eder.



Ne yaptık?



data/merged klasörü içindeki tüm görseller tek tek gezildi. Görsellerin uzantıları kontrol edildi ve TensorFlow ile gerçekten okunup okunamadıkları test edildi.



Kontrol edilen durumlar:



Dosya uzantısı geçerli mi?

Görsel dosyası bozuk mu?

TensorFlow görseli decode edebiliyor mu?

Neden yaptık?



Model eğitiminde bozuk veya okunamayan görseller hata verebilir. Bu yüzden eğitimden önce veri kalitesini kontrol etmek gerekir.



Sunumda nasıl anlatılır?



Eğitimden önce veri kalite kontrolü yaptık. Bozuk, okunamayan veya uygun formatta olmayan görselleri tespit ettik. Çünkü derin öğrenmede veri sayısı kadar veri kalitesi de önemlidir.



98\_sorunlu\_tasi.py



Bu dosya sorunlu görselleri ayrı bir klasöre taşımak için kullanıldı.



Ne yaptık?



Okunamayan veya geçersiz uzantıya sahip görseller data/bad\_images klasörüne taşındı.



Neden yaptık?



Sorunlu görselleri doğrudan silmek yerine ayrı bir klasöre almak daha güvenlidir. Böylece hangi görsellerin veri setinden çıkarıldığı takip edilebilir.



Sunumda nasıl anlatılır?



Kötü görselleri direkt silmedik, ayrı bir klasöre taşıdık. Böylece veri temizleme sürecini takip edilebilir hale getirdik.



02\_gorsel\_maske\_analizi\_yap.py



Bu dosya klasik görüntü işleme aşamasını temsil eder.



Ne yaptık?



Fire, smoke ve natural klasörlerindeki tüm görseller OpenCV ile okundu. Görseller BGR renk uzayından HSV renk uzayına çevrildi. Daha sonra yangın ve duman için maske çıkarıldı.



Uygulanan işlemler:



Görsel OpenCV ile okundu.

Görsel BGR'den HSV'ye çevrildi.

Yangın için kırmızı/turuncu/sarı tonlarını yakalayan fire maskesi oluşturuldu.

Duman için düşük doygunluk ve orta/yüksek parlaklık özelliklerini kullanan smoke maskesi oluşturuldu.

Maskelerdeki beyaz piksel sayıları hesaplandı.

Fire ve smoke piksel sayısına göre karar verildi.

Sonuçlar CSV dosyasına kaydedildi.



Çıktı:



outputs/veri\_analizi\_sonuc\_gelismis.csv

Neden HSV kullandık?



RGB/BGR renk uzayında renk, parlaklık ve doygunluk birlikte temsil edilir. HSV'de ise:



Hue: renk tonu

Saturation: doygunluk

Value: parlaklık



ayrı ayrı ele alınır.



Yangın ve duman renk/parlaklık temelli olaylar olduğu için HSV renk uzayı klasik görüntü işleme için daha uygundur.



Neden maske kullandık?



Maske, görüntüde ilgilendiğimiz bölgeyi beyaz, diğer bölgeleri siyah yapar. Böylece görüntüde yangın veya duman olabilecek piksel sayısını hesaplayabiliriz.



Neden eşik kullandık?



Klasik yöntem öğrenme yapmaz. Bu yüzden karar vermek için belirli eşikler gerekir.



Örneğin:



fire piksel sayısı yüksekse → fire

smoke piksel sayısı yüksekse → smoke

ikisi de düşükse → natural

Bu yöntemin eksisi neydi?



HSV yöntemi renk ve eşiklere bağlıdır. Bu yüzden bazı doğal görüntülerde hata yapabilir.



Örneğin:



güneş ışığı

sis

parlak bulut

beyaz/gri alanlar

turuncu ışık



yangın veya duman gibi algılanabilir.



Sunumda nasıl anlatılır?



İlk aşamada klasik görüntü işleme yöntemi olarak HSV tabanlı maskeleme kullandık. Fire ve smoke maskeleri çıkarıp beyaz piksel sayılarına göre karar verdik. Ancak bu yöntem renk ve eşiklere bağlı olduğu için doğal görüntülerde hata yapabiliyordu. Bu nedenle daha sonra CNN tabanlı derin öğrenme modeline geçtik.



03\_grafigi\_olustur.py



Bu dosya HSV analizinden sonra grafik üretmek için kullanıldı.



Ne yaptık?



veri\_analizi\_sonuc\_gelismis.csv dosyasını okuduk ve çeşitli grafikler oluşturduk.



Üretilen grafikler:



sınıf dağılımı grafiği

fire piksel histogramı

smoke piksel histogramı

doğru/yanlış tahmin grafiği



Çıktılar:



outputs/sinif\_dagilimi.png

outputs/fire\_histogram.png

outputs/smoke\_histogram.png

outputs/dogru\_yanlis.png

Neden yaptık?



Sadece sayısal sonuç görmek yeterli değildir. Grafikler sayesinde veri dağılımı ve HSV yönteminin hangi sınıflarda zorlandığı daha anlaşılır hale gelir.



Sunumda nasıl anlatılır?



HSV analizinden sonra sonuçları grafikleştirdik. Böylece sınıf dağılımını, fire/smoke piksel dağılımlarını ve doğru-yanlış tahmin oranlarını görsel olarak inceledik.



04\_esik\_analizi\_ve\_karmasiklik.py



Bu dosya HSV/eşik tabanlı yöntemin performansını ölçmek için kullanıldı.



Ne yaptık?



CSV dosyasındaki gerçek etiket ve tahmin etiketlerini karşılaştırdık.



Hesaplanan metrikler:



Confusion Matrix

Accuracy

Precision

Recall

F1-score

Macro F1

Weighted F1



Ayrıca en çok karışan sınıf çiftleri listelendi.



Neden yaptık?



Accuracy tek başına yeterli değildir. Modelin hangi sınıfı hangi sınıfla karıştırdığını görmek için confusion matrix gerekir.



Örneğin:



fire görüntüsü smoke tahmin edilmiş mi?

smoke görüntüsü natural tahmin edilmiş mi?

natural görüntü fire ile karışmış mı?



bunları confusion matrix ile görebiliriz.



Sunumda nasıl anlatılır?



HSV yöntemini sadece doğruluk oranı ile değerlendirmedik. Confusion matrix, precision, recall ve F1-score değerlerine baktık. Böylece yöntemin hangi sınıflarda hata yaptığını analiz ettik.



05\_esik\_optimizasyonu.py



Bu dosya fire ve smoke eşiklerini iyileştirmek için kullanıldı.



Ne yaptık?



Farklı fire ve smoke eşik değerleri grid-search mantığıyla denendi. Her eşik kombinasyonu için performans metrikleri hesaplandı.



Optimize edilen temel metrik:



Macro F1



Çıktı:



outputs/esik\_grid\_sonuclari.csv

Neden accuracy yerine Macro F1 kullandık?



Accuracy genel doğru oranını verir. Ancak sınıflar arasında hata dağılımını yeterince iyi göstermez.



Macro F1 ise her sınıfın F1 skorunu ayrı ayrı dikkate alır ve ortalamasını alır. Bu yüzden sınıflar arası dengeyi daha iyi gösterir.



Sunumda nasıl anlatılır?



Eşik değerlerini rastgele seçmek yerine veri temelli olarak grid-search yaptık. En iyi eşikleri belirlerken sadece accuracy'ye değil, sınıflar arasındaki dengeyi daha iyi gösteren Macro F1 skoruna baktık.



06\_cnn\_egitim.py



Bu dosya klasik yöntemden sonra derin öğrenmeye geçişte kullanılan ilk CNN tabanlı modeldir.



Ne yaptık?



Bu dosyada sıfırdan bir CNN tasarlamak yerine önceden eğitilmiş MobileNetV2 modeli kullanıldı. Bu yaklaşım transfer learning olarak adlandırılır.



Uygulanan işlemler:



Görseller data/merged klasöründen yüklendi.

Veri train ve validation olarak ayrıldı.

Görseller 224x224 boyutuna getirildi.

Data augmentation uygulandı.

MobileNetV2 taban modeli yüklendi.

Modelin üzerine sınıflandırma katmanları eklendi.

Model fire/natural/smoke sınıfları için eğitildi.

Eğitim grafikleri ve confusion matrix üretildi.

Model kaydedildi.



Çıktılar:



models/best\_cnn.keras

models/cnn\_fire\_smoke\_natural.keras

outputs/cnn\_egitim\_grafikleri.png

outputs/cnn\_karisiklik\_matrisi.png

Neden Transfer Learning kullandık?



Transfer learning, daha önce büyük veri setlerinde eğitilmiş bir modeli kullanarak daha az veriyle daha iyi sonuç almaya yardımcı olur.



MobileNetV2 daha önce görüntülerden kenar, doku, şekil gibi genel özellikleri öğrenmiştir. Biz bu bilgiyi yangın/duman sınıflandırması için kullandık.



Sunumda nasıl anlatılır?



Klasik HSV yönteminden sonra derin öğrenmeye geçtik. İlk olarak MobileNetV2 tabanlı transfer learning denemesi yaptık. Böylece sıfırdan öğrenmek yerine önceden öğrenilmiş görsel özelliklerden faydalandık.



07\_cnn\_tek\_gorsel\_test.py



Bu dosya eğitilmiş CNN modelini tek bir görsel üzerinde test etmek için kullanıldı.



Ne yaptık?



Kullanıcıdan bir görsel yolu alındı. Görsel modele uygun hale getirildi ve tahmin yapıldı.



Ön işleme:



Görsel 224x224 boyutuna getirildi.

Piksel değerleri 0-1 aralığına normalize edildi.

Batch boyutu eklendi.

Model tahmin yaptı.

Neden yaptık?



Eğitimden sonra modelin tek bir gerçek görsel üzerinde nasıl çalıştığını görmek gerekir.



Sunumda nasıl anlatılır?



Modeli sadece validation set üzerinde değerlendirmedik. Kaydedilen modeli tekrar yükleyip tek bir görsel üzerinde tahmin yaptırdık.



08\_cnn\_opencv\_gorsel.py



Bu dosya OpenCV ile görsel üzerinde tahmini göstermek için kullanıldı.



Ne yaptık?



OpenCV ile görsel okundu. Görsel modele uygun hale getirildi. Tahmin sonucu hem terminale yazdırıldı hem de görselin üzerine yazıldı.



Neden yaptık?



Bu dosya modeli daha görsel ve anlaşılır bir demo haline getirir. Sunumda tahmin sonucunu görsel üzerinde göstermek daha etkilidir.



Sunumda nasıl anlatılır?



Bu aşamada model tahminini sadece terminalde değil, OpenCV ile görselin üzerine yazarak gösterdik.



09\_video\_opencv\_demo.py



Bu dosya video üzerinde yangın/duman tespiti demosu için kullanıldı.



Ne yaptık?



Video dosyası OpenCV ile frame frame okundu. Her frame üzerinde hem klasik görüntü işleme maskeleri hem de CNN tahmini çalıştırıldı.



Kullanılan yapılar:



Fire HSV maskesi

Smoke maskesi

Motion/background subtraction

ROI alanı

Contour/kutu çizimi

CNN tahmini

Tahmin smoothing/oylama

Overlay ve maske pencereleri

Neden yaptık?



Görseller üzerinde başarılı olan modelin video akışında nasıl çalıştığını görmek istedik.



Video dosyaları eğitim için kullanılmadı. Eğitim data/merged içindeki görseller üzerinden yapıldı. Videolar yalnızca demo/test için kullanıldı.



Neden her frame'de CNN tahmini yapılmadı?



Performans için her N frame'de bir CNN tahmini yapıldı. Bu, video demosunun daha akıcı çalışmasını sağlar.



Sunumda nasıl anlatılır?



Video demosunda model her kareyi analiz eder. OpenCV ile maske ve kutu çizimi yapılırken CNN de belirli aralıklarla tahmin üretir. Videolar eğitim için değil, eğitilen modelin gerçekçi senaryoda test edilmesi için kullanılmıştır.



10\_canli\_video\_demo.py



Bu dosya webcam veya canlı kamera görüntüsü üzerinden tahmin yapmak için kullanıldı.



Ne yaptık?



Kamera açıldı. Her frame CNN modeline uygun hale getirildi ve model fire/natural/smoke tahmini yaptı.



Ön işleme:



Frame 224x224 boyutuna getirildi.

Piksel değerleri normalize edildi.

Batch boyutu eklendi.

Model tahmin yaptı.

Neden yaptık?



Bu dosya projeyi gerçek zamanlı kullanıma daha yakın hale getirir.



Sunumda nasıl anlatılır?



Eğitilen modeli kamera görüntüsü üzerinde de test ettik. Böylece proje sadece statik görsel sınıflandırma değil, gerçek zamanlı demo haline geldi.



11\_video\_dosya\_demo.py



Bu dosya eski/alternatif video demo ve Grad-CAM denemesi olarak kullanılabilir.



Ne yaptık?



CNN modeli video dosyası üzerinde çalıştırıldı. Ayrıca MobileNet taban model üzerinden Grad-CAM benzeri ısı haritası üretildi.



Not



Bu dosya mevcut proje düzeninde opsiyonel/alternatif demo dosyasıdır. Video yolları eski konuma göre yazılmış olabilir. Eğer çalıştırılacaksa video yolu güncellenmelidir.



Sunumda nasıl anlatılır?



Bu dosya alternatif demo denemesi olarak arşivlenebilir. Ana sunum akışında 09\_video\_opencv\_demo.py ve 15\_gradcam\_se\_cnn.py daha düzenli kullanılacaktır.



12\_basit\_cnn\_egitim.py



Bu dosya baseline yani temel karşılaştırma modeli olarak basit CNN eğitmek için kullanıldı.



Ne yaptık?



Sıfırdan basit bir CNN modeli kurduk.



Model yapısı genel olarak:



Input

↓

Data Augmentation

↓

Rescaling

↓

Conv2D + MaxPooling

↓

Conv2D + MaxPooling

↓

Conv2D + MaxPooling

↓

Conv2D

↓

GlobalAveragePooling

↓

Dropout

↓

Dense Softmax



Kullanılan temel yapılar:



Data Augmentation

Rescaling

Conv2D

MaxPooling

Global Average Pooling

Dropout

Dense Softmax

Class Weight

EarlyStopping

ModelCheckpoint

ReduceLROnPlateau



Çıktılar:



models/simple\_cnn\_best.keras

models/simple\_cnn\_fire\_smoke\_natural.keras

outputs/simple\_cnn\_egitim\_grafikleri.png

outputs/simple\_cnn\_karisiklik\_matrisi.png

outputs/simple\_cnn\_classification\_report.txt

outputs/simple\_cnn\_metrics.json

Neden baseline model kurduk?



Geliştirilmiş modelin gerçekten daha iyi olup olmadığını anlamak için önce daha basit bir CNN modeli gerekir. Bu model bizim karşılaştırma temelimizdir.



Class weight neden kullandık?



Natural sınıfı diğer sınıflara göre biraz daha az olduğu için sınıflar arasındaki küçük dengesizliği azaltmak amacıyla class weight kullandık.



Dropout neden kullandık?



Dropout, modelin eğitim verisini ezberlemesini azaltmak için kullanılır. Bu sayede overfitting riski düşer.



Global Average Pooling neden kullandık?



Flatten yerine Global Average Pooling kullanmak parametre sayısını azaltır. Böylece model daha hafif olur ve overfitting riski azalabilir.



Sunumda nasıl anlatılır?



Basit CNN modelini baseline olarak kullandık. Böylece geliştirilmiş SE-CNN modelinin gerçekten performans artışı sağlayıp sağlamadığını ölçebildik.



13\_gelistirilmis\_se\_cnn\_egitim.py



Bu dosya projenin final derin öğrenme modelini temsil eder.



Ne yaptık?



Basit CNN modelini geliştirdik ve özel bir SE-CNN mimarisi kurduk.



Basit CNN'den farklı olarak şunlar eklendi:



Batch Normalization

Dropout

SE Attention Block

Class Weight

Data Augmentation



Model yapısı genel olarak:



Input

↓

Data Augmentation

↓

Rescaling

↓

Conv2D + BatchNorm + ReLU

↓

SE Attention Block

↓

MaxPooling + Dropout

↓

Conv2D + BatchNorm + ReLU

↓

SE Attention Block

↓

MaxPooling + Dropout

↓

Conv2D + BatchNorm + ReLU

↓

SE Attention Block

↓

GlobalAveragePooling

↓

Dense + BatchNorm + ReLU

↓

Dropout

↓

Dense Softmax



Çıktılar:



models/se\_cnn\_best.keras

models/se\_cnn\_fire\_smoke\_natural.keras

outputs/se\_cnn\_egitim\_grafikleri.png

outputs/se\_cnn\_karisiklik\_matrisi.png

outputs/se\_cnn\_classification\_report.txt

outputs/se\_cnn\_metrics.json

SE Attention Block nedir?



SE, Squeeze-and-Excitation anlamına gelir.



Mantık:



Feature map içerisindeki kanal bilgileri özetlenir.

Hangi kanalların daha önemli olduğu öğrenilir.

Önemli kanallara daha fazla ağırlık verilir.



Bu projede SE bloğu, modelin yangın ve duman ayrımı için önemli görsel özelliklere daha fazla odaklanmasını sağlamak için kullanıldı.



Batch Normalization neden kullanıldı?



Batch Normalization, ara katmanlardaki dağılımları daha kararlı hale getirir. Bu da eğitimin daha dengeli ilerlemesine yardımcı olur.



Data Augmentation neden kullanıldı?



Modelin farklı görüntü koşullarına daha dayanıklı olması için kullanıldı.



Örneğin:



yatay çevirme

küçük döndürme

zoom

kontrast değişimi



Bu sayede model sadece aynı tip görüntüleri ezberlemek yerine farklı varyasyonları da öğrenir.



Class weight neden kullanıldı?



Natural sınıfı daha az olduğu için modelin bu sınıfı ihmal etmemesi amacıyla kullanıldı.



Sunumda nasıl anlatılır?



Final model olarak geliştirilmiş SE-CNN kullandık. Bu modelde Batch Normalization ile eğitimi daha kararlı hale getirdik, Dropout ile overfitting riskini azalttık, Data Augmentation ile veri çeşitliliğini artırdık ve SE Attention Block ile modelin önemli özellik kanallarına odaklanmasını sağladık.



14\_model\_karsilastirma.py



Bu dosya farklı yaklaşımları karşılaştırmak için kullanıldı.



Ne yaptık?



Üç yaklaşım karşılaştırıldı:



Klasik HSV + eşik yöntemi

Basit CNN

Geliştirilmiş SE-CNN



Karşılaştırılan metrikler:



Accuracy

Macro Precision

Macro Recall

Macro F1

Weighted F1

Fire Recall

Natural Recall

Smoke Recall



Çıktılar:



outputs/model\_karsilastirma.csv

outputs/model\_karsilastirma\_grafigi.png

Neden yaptık?



Sadece “model eğittik” demek yeterli değildir. Hangi yöntemin daha iyi olduğunu göstermek için karşılaştırma yapmak gerekir.



Sunumda nasıl anlatılır?



Projede klasik yöntem, basit CNN ve geliştirilmiş SE-CNN modellerini aynı metriklerle karşılaştırdık. Böylece geliştirilmiş modelin gerçekten performans artışı sağladığını gösterdik.



15\_gradcam\_se\_cnn.py



Bu dosya modelin kararını açıklanabilir hale getirmek için kullanıldı.



Ne yaptık?



Eğitilmiş SE-CNN modeli yüklendi. Verilen bir görüntü üzerinde tahmin yapıldı. Daha sonra Grad-CAM benzeri ısı haritası oluşturuldu.



Çıktı:



outputs/gradcam\_sonuc.png

Grad-CAM ne işe yarar?



Grad-CAM, modelin karar verirken görüntünün hangi bölgesine odaklandığını gösterir.



Örneğin:



Fire görüntüsünde alev bölgesine mi bakıyor?

Smoke görüntüsünde duman bölgesine mi bakıyor?

Natural görüntüde belirgin bir yangın/duman alanı olmadığı için odak dağınık mı?



bunu görmemizi sağlar.



Neden kullandık?



Derin öğrenme modelleri genellikle kara kutu gibi çalışır. Grad-CAM ile modelin kararını görsel olarak yorumlayabiliriz.



Sunumda nasıl anlatılır?



Model sadece tahmin sonucu üretmedi. Grad-CAM ile modelin görüntüde hangi bölgelere odaklandığını görselleştirdik. Bu da modelin daha açıklanabilir olmasını sağladı.



Sunum İçin Ana Anlatım Sırası



Sunumda kod dosyalarını tek tek okumak yerine şu hikayeyle anlatmak daha doğru olur:



1\. Veri setini hazırladık



Önce fire, smoke ve natural görsellerinin sayısını kontrol ettik. Natural sınıfında bazı kötü görseller çıkarıldığı için 843 görsel kaldı.



2\. Veri kalitesini kontrol ettik



Bozuk veya okunamayan görselleri ayırdık. Çünkü modelin doğru öğrenmesi için veri kalitesi önemlidir.



3\. Klasik görüntü işleme yöntemi denedik



HSV renk uzayında fire ve smoke maskeleri oluşturduk. Piksel sayılarına göre karar verdik.



4\. Klasik yöntemin sınırlı kaldığını gördük



HSV yöntemi renk ve eşiklere bağlı olduğu için bazı doğal görüntülerde hata yapabildi.



5\. Derin öğrenmeye geçtik



CNN modelleriyle görüntülerden özellikleri modelin öğrenmesini sağladık.



6\. Basit CNN modeli kurduk



Basit CNN modelini baseline olarak kullandık.



7\. Geliştirilmiş SE-CNN modeli kurduk



Batch Normalization, Dropout, Data Augmentation, Class Weight ve SE Attention Block ekledik.



8\. Modelleri karşılaştırdık



HSV, Simple CNN ve Improved SE-CNN modellerini aynı metriklerle karşılaştırdık.



9\. Grad-CAM ile modeli açıklanabilir hale getirdik



Modelin karar verirken görüntünün hangi bölgesine odaklandığını görselleştirdik.



10\. Video ve kamera demosu yaptık



Eğitim görseller üzerinden yapıldı. Videolar ise sadece test ve demo için kullanıldı.



Hocadan Gelebilecek Kritik Sorular

Neden HSV ile başladınız?



Çünkü klasik görüntü işleme ile yangın ve dumanın renk/parlaklık özelliklerini basit ve açıklanabilir şekilde test etmek istedik.



Neden CNN'e geçtiniz?



Çünkü HSV yöntemi sadece renk ve eşiklere bağlıydı. CNN ise görüntülerdeki renk, doku, kenar ve şekil gibi özellikleri veriden öğrenebilir.



Basit CNN neden gerekliydi?



Geliştirilmiş modelin başarısını kıyaslamak için baseline model gerekiyordu.



SE-CNN ile ne kattınız?



SE Attention Block ekleyerek modelin önemli özellik kanallarına daha fazla odaklanmasını sağladık.



Class weight neden kullandınız?



Natural sınıfı biraz daha az olduğu için sınıflar arasındaki küçük dengesizliği azaltmak istedik.



Dropout neden kullandınız?



Overfitting riskini azaltmak için kullandık.



Batch Normalization neden kullandınız?



Eğitimi daha kararlı hale getirmek için kullandık.



Grad-CAM neden kullandınız?



Modelin kararını açıklanabilir hale getirmek için kullandık.



Videolar eğitimde kullanıldı mı?



Hayır. Eğitim görseller üzerinden yapıldı. Videolar sadece demo/test için kullanıldı.

