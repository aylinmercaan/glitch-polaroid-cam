# Glitch Polaroid Kamera (v1.0)

Webcam görüntüsünde silüetinden RGB "hayalet" izleri çıkaran, iki elle kadraj işareti yapıp 2 saniye tuttuğunda o anı tarih damgalı sanal bir Polaroid'e dönüştüren bir bilgisayarlı görü projesi.

Python, OpenCV ve MediaPipe (Tasks API) ile yazıldı.

## Nasıl çalışıyor?

1. **Kare tamponu:** Son N kare `collections.deque` ile hafızada tutulur.
2. **RGB zaman gecikmesi:** Mavi, yeşil ve kırmızı kanallar farklı gecikmelerle (ör. 0 / 5 / 10 kare) alınıp birleştirilir. Hareketsiz bölgeler normal görünür, hareket eden bölgelerde renkli izler oluşur.
3. **Silüet ayırma:** MediaPipe Image Segmenter (`selfie_segmenter`) ile her kare için 0–1 arası bir kişi maskesi üretilir.
4. **Hayalet kompozisyonu:** Her kanal, kendi zamanındaki maskeyle şimdiki kareyle karıştırılır. Böylece izler sadece vücuttan çıkar, arka plan temiz kalır.
5. **El takibi:** MediaPipe Hand Landmarker ile iki elin 21'er noktası bulunur.
6. **Kadraj jesti (kural tabanlı):** Tam iki el görünüyorsa, her elde başparmak (2→4) ile işaret parmağı (5→8) arasındaki açı 60–120° aralığındaysa ve eller hem yatayda hem dikeyde yeterince uzaksa (karşı köşeler) jest kabul edilir.
7. **Durum makinesi:** `CANLI → SAYIM → DONDUR`. Jest 2 saniye kesintisiz tutulursa o anki glitch karesi dondurulur.
8. **Polaroid:** Kare ortadan kare olarak kırpılır, kırık beyaz çerçeve ve kalın alt şerit eklenir, alta tarih ve saat yazılır.
9. **Gösterim ve kayıt:** Kart ekranda belirerek süzülür ve `polaroidler/` klasörüne PNG olarak kaydedilir.

## Kurulum

```bash
pip install -r requirements.txt
```

Model dosyalarını indirip `.py` dosyasıyla aynı klasöre koyun:

- `selfie_segmenter.tflite`: https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite
- `hand_landmarker.task`: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

> Not: MediaPipe 0.10.31 ve sonrasında eski `mp.solutions` arayüzü kaldırıldı. Bu proje Tasks API kullanır, internetteki `mp.solutions` örnekleri bu sürümlerde çalışmaz.

## Kullanım

```bash
python glitch-polaroid-cam.py
```

- Kameraya geçip hareket edin: Silüetinizden renkli izler çıkar.
- İki elinizle karşı köşelerde birer "L" yaparak kadraj işareti yapın ve 2 saniye tutun.
- Fotoğraf `polaroidler/polaroid_YYYYAAGG_SSDDss.png` olarak kaydedilir.
- `q`: çıkış · `p`: (DEBUG) el bilgisini terminale yazdır
- Kod içindeki `DEBUG = True/False` ile landmark noktaları ve durum etiketi açılıp kapatılır.

## Bilinen sınırlamalar

**Glitch efekti**
- Gecikme saniye değil kare cinsinden. FPS düştükçe (düşük ışık, ağır işlem) izlerin süresi uzar.
- Webcam otomatik pozlaması ve gürültüsü, hareket olmasa bile anlık renk titremelerine yol açabilir.
- Hayalet kalitesi tamamen maskeye bağlı: Saç uçları, parmak araları ve tutulan nesneler kesilebilir. Maske kenarlarında hafif renkli bir hale görülebilir.

**Segmentasyon**
- Selfie mesafesi için tasarlandı (yaklaşık 2 m'ye kadar). Uzaklaştıkça kalite düşer.
- Düşük ışıkta veya arka planla aynı renkte kıyafetle maske delikli ve titrek olur.
- Karedeki tüm kişiler "insan" sayılır.

**El takibi ve jest**
- Hızlı harekette eller bir iki kare kaybolabilir, noktalar titrer.
- Aynalanmış görüntüde MediaPipe Tasks'ın handedness etiketi ters çıkıyor (sağ el = `Left`). Bu yüzden jest kuralları etikete değil konuma dayanır.
- Kurallar 2 boyutlu çalışır: Kameraya doğru eğilen eller farklı açı verir.
- Diğer parmakların kapalı olup olmadığına bakılmaz. 2 saniyelik tutma şartı yanlış alarmların çoğunu süzer, ama hepsini değil.
- Eşikler (60–120°, %25 / %15 mesafe) tek kişi ve tek ortamda test edilerek seçildi.

**Zamanlama ve performans**
- Her karede iki model çalıştığı için FPS belirgin şekilde düşebilir.
- Windows'ta `time.monotonic()` yaklaşık 16 ms çözünürlüklü olduğundan MediaPipe zaman damgaları çakışıyordu (`Input timestamp must be monotonically increasing`). Bu yüzden `time.perf_counter()` kullanıldı.
- Geri sayım saat tabanlıdır (FPS'ten bağımsız), ama düşük FPS'te kesik görünebilir.

**Polaroid**
- Ortadan kare kırpma, karenin sağ ve sol kenarlarını atar. Yatay kamera varsayılır.
- Kaydedilen kart 330×385 piksel, düşük çözünürlüklüdür.
- OpenCV fontları Türkçe karakterleri desteklemez, bu yüzden tarih sayısal yazılır.
- Windows'ta Türkçe karakter içeren yollara `cv2.imwrite` sessizce yazamaz (`False` döndürür).

## Gelecek fikirler

- Ellerden çizilen canlı vizör çerçevesi (içi orijinal, dışı karartılmış)
- Polaroid'in sadece çerçevelenen alanı çekmesi
- Daha güçlü glitch: sönümlenen çoklu echo izleri, doygun renkli hayaletler
- Sayım için titreme toleransı, yüksek çözünürlüklü kayıt, FPS göstergesi
