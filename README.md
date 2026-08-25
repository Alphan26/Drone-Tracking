# Drone-Tracking

Havadaki diğer drone'ları tespit edip takip eden, İHA üzerinde çalışacak bir görüş sistemi.

Amaç bir drone'a "gözlerini" vermek: uçuş sırasında kameradan gelen görüntüde başka bir drone'u bulmak, ona kalıcı bir kimlik (ID) atamak ve kare kare takip etmek. Bu, yer istasyonunda değil, drone'un kendi üzerindeki bilgisayarda gerçek zamanlı çalışacak şekilde tasarlanıyor.

> **Durum:** Aktif geliştirme. Tespit modeli eğitiliyor, takip pipeline'ı yazıldı. Pixhawk entegrasyonu henüz başlamadı — detay için [Yol Haritası](#yol-haritası).

---

## İçindekiler

- [Problem](#problem)
- [Sistem Mimarisi](#sistem-mimarisi)
- [Donanım](#donanım)
- [Depo Yapısı](#depo-yapısı)
- [Kurulum](#kurulum)
- [Veri Seti Hazırlama](#veri-seti-hazırlama)
- [Eğitim](#eğitim)
- [Sonuçlar](#sonuçlar)
- [Çıkarım ve Takip](#çıkarım-ve-takip)
- [Bilinen Sorunlar](#bilinen-sorunlar)
- [Yol Haritası](#yol-haritası)
- [Teşekkür ve Lisans](#teşekkür-ve-lisans)

---

## Problem

Havadan havaya drone tespiti, yerden yapılan tespitten belirgin biçimde zor. Nedenleri:

| Zorluk | Açıklama |
|---|---|
| **Nesne çok küçük** | Hedef drone genelde görüntüde 10–30 piksel. Bazen tek haneli. |
| **Arka plan karmaşık** | Gökyüzü, bulut, ağaç hattı, güneş parlaması sürekli değişir. |
| **Kuş karışıklığı** | Uzaktan bir kuş ile bir quadcopter neredeyse aynı görünür. En sık yanlış pozitif kaynağı budur. |
| **Çift hareket** | Hem kamera hem hedef hareket ediyor. Klasik arka plan çıkarma yöntemleri işe yaramaz. |
| **Sınırlı güç bütçesi** | Model, İHA üzerindeki gömülü bir bilgisayarda gerçek zamanlı koşmalı. Sunucu GPU'su yok. |

Bu yüzden proje, küçük nesnelerde iyi olan bir tespit modelini (D-FINE) gömülü donanımda hızlandırılmış (TensorRT) biçimde çalıştırıp üstüne hafif bir takip algoritması (ByteTrack) koyuyor.

---

## Sistem Mimarisi

```mermaid
flowchart LR
    CAM[Kamera] --> PRE[Ön işleme<br/>640x640, RGB, normalize]
    PRE --> DET[D-FINE-S<br/>TensorRT engine]
    DET --> BOX[Kutular + skorlar]
    BOX --> TRK[ByteTrack<br/>ID atama]
    TRK --> OUT[Kimlikli hedefler]
    OUT --> VID[Videoya çizim<br/>+ FPS raporu]
    OUT -.planlanan.-> MAV[MAVLink --> Pixhawk]

    style DET fill:#2d6a9f,color:#fff
    style TRK fill:#2d6a9f,color:#fff
    style MAV stroke-dasharray: 5 5
```

**Neden bu parçalar:**

- **D-FINE-S** — Transformer tabanlı, NMS gerektirmeyen bir tespit modeli. Kullanılan varyant 10,2 milyon parametre; gömülü donanım için yeterince küçük, küçük nesnelerde YOLO ailesine göre daha iyi kutu hassasiyeti veriyor.
- **TensorRT** — Modeli hedef donanıma özel derleyip FP16'ya indirir. Jetson'da PyTorch'a göre birkaç kat hızlanma sağlar.
- **ByteTrack** — Tespitleri kareler arası eşleştirip kalıcı ID verir. Düşük skorlu tespitleri de değerlendirdiği için hedef bir an kaybolduğunda ID'yi korur. Bu, küçük ve titrek hedeflerde önemli.

---

## Donanım

| Bileşen | Model | Görevi |
|---|---|---|
| Yardımcı bilgisayar | **NVIDIA Jetson Orin Nano** | Görüntü işleme, tespit, takip |
| Uçuş kontrolcüsü | **Pixhawk 2.4.8** | Uçuş kontrolü, telemetri |
| Kamera | — | Jetson'a bağlı (CSI veya USB) |

Jetson ile Pixhawk arasındaki bağlantı seri port (UART) üzerinden MAVLink ile kurulacak. **Bu katman henüz yazılmadı.**

Eğitim ayrı bir makinede yapılıyor: RTX 4070 Laptop (8 GB VRAM), CUDA 12.1, Python 3.10.

---

## Depo Yapısı

```
.
├── D-FINE/                          # D-FINE (upstream) + projeye ozel configler
│   ├── configs/
│   │   ├── dataset/drone-coco.yml            # Tek sinifli drone veri seti tanimi
│   │   └── dfine/
│   │       ├── dfine_hgnetv2_s_coco.yml      # Ana egitim configi (8 GB VRAM'e gore)
│   │       └── include/{dataloader,optimizer}.yml
│   ├── fix-coco-categories.py       # COCO kategori ID'lerini 0'a normalize eder
│   ├── downsample-data.py           # Veri seyreltme (su an tamami yorumda)
│   └── monitor.sh                   # Egitim sirasinda sicaklik/throttle kaydi
│
├── wosdec-to-coco.py                # WOSDETC -> COCO donusturucu (video -> frame)
├── create-subset.py                 # COCO veri setinden kucuk alt kume
├── data-analysis.py                 # Sinif/etiket dagilimi
├── visualize-birds.py               # Drone-vs-Bird etiketlerini gorsellestir
│
├── drone-tracking-bytetrack.py      # ANA PIPELINE: TensorRT + ByteTrack
├── dfine.py                         # HuggingFace D-FINE ile hizli test
├── test-inference.py                # SAHI + YOLO dilimli cikarim denemesi
├── vision-transformer.py            # ViT-B/16 denemesi
│
├── docs/dfine-egitim-notlari.md     # Egitim parametrelerinin calisma notlari
└── requirements.txt
```

Veri setleri, model ağırlıkları (`*.pth`), TensorRT engine'leri ve eğitim çıktıları `.gitignore` ile hariç tutulmuştur.

---

## Kurulum

```bash
git clone https://github.com/Alphan26/Drone-Tracking.git
cd Drone-Tracking

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

`requirements.txt` PyTorch'un CUDA 12.1 sürümünü resmi indeksten çeker (`--extra-index-url` satırı dosyanın başında). **CPU-only** kurulum için o satırı silip `torch` satırlarındaki `+cu121` ekini kaldırın.

TensorRT pipeline'ını çalıştıracaksanız ek olarak:

```bash
pip install tensorrt pycuda
```

Bunlar platforma özel olduğu için ana bağımlılık listesine pinlenmedi. Jetson'da TensorRT zaten JetPack ile birlikte gelir, pip ile kurmayın.

---

## Veri Seti Hazırlama

Kaynak veri seti **WOSDETC / Drone-vs-Bird**: gökyüzünde drone içeren videolar ve kare bazlı etiketler.

```bash
# 1) Videolardan sadece etiketli kareleri cikar, COCO formatina cevir
python wosdec-to-coco.py \
    --videos_dir      /path/to/videos \
    --annotations_dir /path/to/annotations \
    --output_dir      D-FINE/datasets/coco_output \
    --val_ratio       0.15

# 2) Kategori ID'lerini 0'a normalize et (D-FINE tek sinifta 0 bekler)
python D-FINE/fix-coco-categories.py

# 3) Dagilimi kontrol et
python data-analysis.py
```

**Önemli:** train/val ayrımı **video bazında** yapılır, kare bazında değil. Aynı videonun kareleri hem eğitime hem doğrulamaya düşerse val skoru şişer ve model olduğundan iyi görünür.

Kullanılan alt küme:

| Bölüm | Görüntü | Etiket |
|---|---|---|
| train | 20.500 | 23.385 |
| val | 2.072 | 1.873 |

Tek sınıf: `0 = drone`.

---

## Eğitim

```bash
cd D-FINE
python train.py -c configs/dfine/dfine_hgnetv2_s_coco.yml --use-amp --seed=0

# Yarida kalan egitime devam:
python train.py -c configs/dfine/dfine_hgnetv2_s_coco.yml --use-amp --seed=0 \
    -r output/dfine_hgnetv2_s_coco/last.pth
```

Eğitim boyunca donanım sağlığını kaydetmek için:

```bash
./D-FINE/monitor.sh          # kayda basla
./D-FINE/monitor.sh ozet     # sabah ozeti (sicaklik, throttle)
```

### Ayarlar ve gerekçeleri

| Parametre | Değer | Neden |
|---|---|---|
| Backbone | HGNetv2-B0 | D-FINE-S varyantı, 10,2M parametre |
| Girdi | 640×640 | Multi-scale 480–800 arası açık |
| `total_batch_size` | 8 | 8 GB VRAM'de 16 OOM veriyordu |
| `lr` | 1e-4 | Batch 16→8 düştüğü için lineer ölçeklendi |
| backbone `lr` | 5e-5 | Pretrained ağırlıklar daha yavaş güncellensin |
| Optimizer | AdamW | — |
| AMP | açık | FP16 karışık hassasiyet, bellek ve hız |
| `epochs` | 80 | LR düşüşleri: epoch 25 ve 50 (gamma 0.1) |
| Augmentation stop | epoch 65 | Son epoch'larda ağır augmentation kapanır |

Config parametrelerinin ne işe yaradığı [`docs/dfine-egitim-notlari.md`](docs/dfine-egitim-notlari.md) içinde ayrıntılı anlatılıyor.

---

## Sonuçlar

27 epoch koşturulmuş hâliyle en iyi doğrulama skoru:

| Metrik | Değer |
|---|---|
| **mAP@0.5:0.95** | **0.4378** |
| mAP@0.5 | 0.8486 |
| mAP@0.75 | 0.3777 |
| mAP (küçük nesne) | 0.3045 |
| mAP (orta nesne) | 0.5330 |
| mAP (büyük nesne) | 0.7560 |

**Nasıl okunmalı:** mAP@0.5 = 0.85, "drone'u buldu mu?" sorusuna büyük ölçüde evet diyor. Ama mAP@0.75 = 0.38, kutunun tam yerine oturmasında zorlandığını gösteriyor. Küçük nesne skorunun (0.30) büyük nesnenin (0.76) yarısından az olması, projenin asıl zorluğunu doğruluyor: uzaktaki drone hâlâ problem.

---

## Çıkarım ve Takip

Eğitilen modeli TensorRT engine'ine çevirdikten sonra:

```bash
python drone-tracking-bytetrack.py
```

Ayarlar `main()` fonksiyonunun başında sabit olarak duruyor, kendinize göre düzenleyin:

```python
engine_path = "dfine_s_coco_fp16.engine"   # TensorRT engine yolu
video_path  = "drone-video-2.mp4"          # canli kamera icin: 0
output_path = "output_tracked.mp4"
conf_thresh = 0.5
class_names = {0: "drone", 1: "bird"}      # egitim veri setindeki sinif sirasi
```

Çıktı olarak kimlik atanmış kutuların çizildiği bir video ve ayrıntılı bir performans raporu üretir. Rapor, pipeline'ın her adımını ayrı ayrı ölçer:

```
İŞLEM SÜRELERİ (milisaniye)
İşlem             Ortalama      Std      Min      Max      P95      P99
read                   ...
preprocess             ...
inference              ...
tracking               ...
annotation             ...
```

Bu ayrıştırma önemli: gömülü donanımda darboğazın gerçekten modelde mi yoksa görüntü okuma/çizim tarafında mı olduğunu görmeden optimize etmek anlamsız.

### Diğer denemeler

- [`dfine.py`](dfine.py) — HuggingFace üzerinden hazır D-FINE ile tek görüntü testi. Kurulumun doğruluğunu hızlıca kontrol etmek için.
- [`test-inference.py`](test-inference.py) — SAHI ile dilimli çıkarım (görüntüyü parçalara bölüp her parçada ayrı tespit). Küçük nesne için umut verici ama gerçek zamanlı çalışmak için maliyetli.
- [`vision-transformer.py`](vision-transformer.py) — ViT-B/16 sınıflandırma denemesi.

---

## Bilinen Sorunlar

**1. Model 4. epoch'tan sonra ezberlemeye başlıyor.**

Doğrulama skoru epoch 4'te zirve yapıp sonra düzenli olarak geriliyor, train loss ise düşmeye devam ediyor — ders kitabı overfitting tablosu:

| epoch | lr | train loss | mAP@0.5:0.95 |
|---:|---:|---:|---:|
| 4 | 5e-5 | 17.26 | **0.4378** |
| 14 | 5e-5 | 16.39 | 0.4266 |
| 23 | 5e-5 | 16.00 | 0.4045 |
| 25 | 5e-6 | 15.72 | 0.4088 |
| 26 | 5e-6 | 15.66 | 0.4094 |

Epoch 25'teki learning rate düşüşü gerilemeyi durdurdu ve hafif bir toparlanma getirdi, ama zirveye dönmedi. Denenecekler: LR milestone'larını çok daha erkene çekmek ([25, 50] → [8, 20]), başlangıç LR'sini düşürmek, veri setini büyütmek.

**2. Kuş/drone ayrımı henüz yok.** Model tek sınıfla (`drone`) eğitildi. Takip pipeline'ı `{0: "drone", 1: "bird"}` sözlüğüne hazır ama iki sınıflı bir model henüz eğitilmedi.

**3. Pixhawk entegrasyonu yok.** Depoda MAVLink kodu bulunmuyor.

**4. `downsample-data.py` tamamen yorum satırında.** 121 satırın 2'si aktif. Referans olarak duruyor.

**5. Bazı yardımcı scriptlerde yol adları sabit.** `fix-coco-categories.py`, `visualize-birds.py` ve `data-analysis.py` içinde mutlak/Windows yolları var; kendi ortamınıza göre düzenlemeniz gerekir.

---

## Yol Haritası

- [x] WOSDETC → COCO veri dönüştürme
- [x] D-FINE-S ile tek sınıflı drone tespiti eğitimi
- [x] TensorRT + ByteTrack takip pipeline'ı
- [x] Pipeline adım adım gecikme/FPS ölçümü
- [ ] Overfitting'i çözüp mAP'i yükseltmek
- [ ] İki sınıflı model (drone vs kuş)
- [ ] Modeli Jetson Orin Nano'da TensorRT'ye derleyip gerçek FPS ölçmek
- [ ] Küçük nesne performansı için dilimli çıkarım (SAHI) değerlendirmesi
- [ ] MAVLink köprüsü: hedef konumunu Pixhawk'a iletmek
- [ ] Gerçek uçuş testleri

---

## Teşekkür ve Lisans

Tespit modeli [D-FINE](https://github.com/Peterande/D-FINE) üzerine kuruludur (Peterande ve ark.). `D-FINE/` klasörü upstream depodan alınmıştır ve kendi lisansını (Apache-2.0) korur — bkz. [`D-FINE/LICENSE`](D-FINE/LICENSE).

Takip için [supervision](https://github.com/roboflow/supervision) kütüphanesinin ByteTrack uygulaması kullanılmaktadır.

Veri seti: WOSDETC Drone-vs-Bird Detection Challenge.
