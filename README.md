# Drone Nesne Tespiti ve Takibi

> Real-time object detection and multi-object tracking on drone footage, combining multiple YOLO models with a Kalman-filter tracker written from scratch.

Drone (İHA) görüntülerinde araç, motosiklet ve insanları **YOLO** modelleriyle tespit edip kareler boyunca takip eden Python projesi. İki modeli aynı anda çalıştırıp sonuçlarını birleştirir, her nesneye kalıcı bir numara verir, hareketini **Kalman filtresiyle** tahmin eder ve modelleri her karede çalıştırmadan akıcı bir takip sağlar.

![Uygulama ekran görüntüsü](docs/ekran_1.png)

## Özellikler
- **İki farklı model, tek sonuç:** Tepeden çekim için hava görüntüsü modeli (DOTA veri setiyle eğitilmiş OBB) ve motor/insan için normal COCO modeli birlikte çalışır. Her model kendi görüntü boyutunda çalışır, aynı nesneyi iki model de bulursa çift kutu elenir (modeller arası NMS).
- **Sıfırdan yazılmış Kalman filtreli takipçi:** Hareket tahmini, iki aşamalı eşleştirme (örtüşme + merkez uzaklığı), onay eşiği ve kayıp toleransı. Bir nesne birkaç kare görünmez olsa da numarasını korur.
- **Seyrek tespit:** Modeller her N karede bir çalışır, aradaki kareler Kalman tahminiyle doldurulur. İşlemcide FPS'i belirgin şekilde artırır.
- Türkçe etiketler, nesne başına hareket izi, anlık FPS ve `TESPIT / TAHMIN` göstergesi
- İşlenmiş videoyu ve README için ekran görüntülerini otomatik kaydetme
- 17 birim testi (pytest)

## Ekran görüntüleri
| | |
|---|---|
| ![Ekran 2](docs/ekran_2.png) |  |

Her kutunun üstünde nesnenin numarası, türü ve güven skoru (`#4 kucuk arac 0.71`) yazar; renkli çizgi nesnenin geçtiği yoldur. Gri kutular henüz numara almamış (onaylanmamış) tespitlerdir. Sol üstteki panel FPS'i, ekrandaki ve toplam nesne sayısını ve karenin modelle mi (`TESPIT`) yoksa tahminle mi (`TAHMIN`) işlendiğini gösterir.

## Kalman filtresi ne işe yarıyor?
![Kalman takip grafiği](docs/kalman_takip.png)

Mavi noktalar modelin 3 karede bir verdiği gürültülü tespitler, turuncu çizgi takipçinin her kare için ürettiği konumdur. Gri alanda nesne görünmüyor ve model hiçbir şey bulamıyor; takipçi nesnenin son hızıyla ilerlemeye devam ediyor ve nesne tekrar göründüğünde **aynı numarayla** yakalıyor. (Grafik sentetik veriyle, projenin kendi `KalmanTracker` sınıfı kullanılarak üretildi.)

## Mimari
```mermaid
flowchart LR
    V[Video karesi] --> Q{Tespit karesi mi?<br/>her N karede bir}
    Q -- Evet --> M1[Hava modeli<br/>yolo11n-obb, 1024]
    Q -- Evet --> M2[Normal model<br/>yolo11n, 1280]
    M1 --> NMS[merge_detections<br/>çift kutuları ele]
    M2 --> NMS
    NMS --> U[KalmanTracker.update<br/>tahmin + eşleştir + düzelt]
    Q -- Hayır --> P[KalmanTracker.predict_only<br/>sadece tahmin]
    U --> H[TrackHistory<br/>hareket izi]
    P --> H
    H --> D[draw<br/>kutu, etiket, iz, panel]
    D --> O[Ekran / video / ekran görüntüsü]
```

| Dosya | Görevi |
|---|---|
| `src/main.py` | Komut satırı ve ana döngü |
| `src/detectors.py` | YOLO modellerini (normal / OBB) tek arayüzde toplar |
| `src/tracker.py` | Tespit birleştirme (NMS) ve Kalman takipçisi |
| `src/kalman.py` | Sabit hız modelli Kalman filtresi |
| `src/config.py` | Sınıflar, Türkçe etiketler, model tanımı |
| `src/track_history.py` | Nesne başına konum geçmişi |
| `src/fps_counter.py` | FPS ölçümü |
| `src/draw.py` | Görselleştirme |
| `tests/` | Birim testleri |

## Takip algoritması
1. **Tahmin:** Her karede her nesnenin yeni konumu sabit hız modeliyle tahmin edilir. Durum vektörü: `[cx, cy, w, h, vx, vy]`.
2. **Eşleştirme:** Tespit karelerinde yeni kutular, tahmin edilen kutularla önce örtüşmeye (IoU) göre eşleştirilir. Kalanlar merkez uzaklığına göre eşleştirilir; bu ikinci adım, hızı henüz öğrenilmemiş hızlı nesnelerin kaybolmasını önler.
3. **Düzeltme:** Eşleşen nesnenin Kalman durumu ölçümle güncellenir, hız kendiliğinden öğrenilir. Gürültü değerleri kutu boyutuyla ölçeklenir, böylece yakın (büyük) ve uzak (küçük) nesnelerde dengeli çalışır.
4. **Yaşam döngüsü:** Yeni bir nesne 2 tespit karesinde görülünce numara alır; 5 tespit karesi boyunca bulunamazsa silinir.

## Karşılaşılan sorunlar ve çözümler
| Sorun | Sebep | Çözüm |
|---|---|---|
| Tepeden çekimde araçlar hiç tanınmadı | COCO modeli araçları çoğunlukla yandan/önden görmüş | Hava görüntüsüyle eğitilmiş OBB modeli eklendi |
| `imgsz 640`'ta motorlar kayboldu | Küçültülmüş görüntüde motorlar birkaç piksele iniyor; OBB modelinde motor sınıfı yok | İki model birlikte, her biri kendi boyutunda (OBB 1024, COCO 1280) |
| İki model aynı arabaya iki kutu çizdi | Modeller birbirinden habersiz | Modeller arası NMS: örtüşen kutulardan güveni yüksek olan tutulur |
| İki model kullanınca FPS yarıya düştü | Her karede iki ağ çalışıyor | Seyrek tespit + Kalman tahmini |
| Hızlı araçlar ilk karelerde sürekli yeni numara aldı | Kalman henüz hızı bilmiyor, kutular örtüşmüyor | Merkez uzaklığıyla ikinci eşleştirme aşaması (birim testiyle doğrulandı) |

## Kurulum
Gereken: Python 3.10 veya üstü.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

## Kullanım
`videos/` klasörüne bir drone videosu koy (örneğin Pexels'ta "drone traffic" araması), sonra:

```bash
# Önerilen: iki model birlikte
python src/main.py --source videos/ornek.mp4 --save --models yolo11n-obb.pt:1024 yolo11n.pt:1280

# Tek model (en hızlı)
python src/main.py --source videos/ornek.mp4 --save

# README için 3 ekran görüntüsü kaydet
python src/main.py --source videos/ornek.mp4 --models yolo11n-obb.pt:1024 yolo11n.pt:1280 --snapshots 3
```

| Parametre | Açıklama | Varsayılan |
|---|---|---|
| `--source` | Video yolu ya da webcam için `0` | zorunlu |
| `--models` | Bir ya da daha fazla model, isteğe bağlı `:boyut` ile | `yolo11n-obb.pt` |
| `--conf` | Minimum güven skoru | `0.2` |
| `--detect-every` | Modelleri kaç karede bir çalıştır (1 = her kare) | `3` |
| `--merge-iou` | İki kutunun aynı nesne sayılacağı örtüşme oranı | `0.45` |
| `--save` | İşlenmiş videoyu `outputs/` klasörüne kaydet | kapalı |
| `--snapshots` | `docs/` klasörüne kaydedilecek ekran görüntüsü sayısı | `0` |
| `--no-show` | Pencere açma | kapalı |

Testler:
```bash
pytest
```

## Sonuçlar
<!-- Kendi ölçümlerini buraya yaz -->
| Modeller | `--detect-every` | Donanım | Ortalama FPS | Takip edilen nesne |
|---|---|---|---|---|
| yolo11n-obb:1280 | 1 | (işlemci) | ... | ... |
| yolo11n-obb:1024 + yolo11n:1280 | 1 | (işlemci) | ... | ... |
| yolo11n-obb:1024 + yolo11n:1280 | 3 | (işlemci) | ... | ... |

## Yol haritası
- [x] Çoklu model birleştirme
- [x] Kalman filtresiyle hareket tahmini
- [x] Seyrek tespit + tahminle ara kareleri doldurma
- [ ] Kalman hızından araç hızı (km/s) tahmini
- [ ] Yasak bölge (sanal çit) ihlal alarmı
- [ ] VisDrone veri setiyle tek model eğitme (drone açısından motor, insan, araba)
- [ ] Görüntüyü parçalara bölerek tespit (SAHI) ile çok küçük nesneler
- [ ] ONNX'e dönüştürüp C++ ile çıkarım
