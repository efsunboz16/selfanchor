<div align="center">

# SelfAnchor

**Tek kameranın kendi ipuçlarıyla uzak mesafe derinlik düzeltmesi**

Kamera görüntüsünden üretilen metrik çapalar (temas noktası, şerit genişliği, araç genişliği) dondurulmuş bir derinlik temel modeline verilir; LiDAR olmadan uzak mesafedeki derinlik hatası düşer.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![Aşama 1](https://img.shields.io/badge/A%C5%9Fama%201-tamamland%C4%B1-2ea44f)
![Aşama 2](https://img.shields.io/badge/A%C5%9Fama%202-planland%C4%B1-lightgrey)

<img src="docs/figures/07_gercek_hat.png" width="820" alt="SelfAnchor hattı gerçek bir KITTI karesinde">

</div>

---

## Öne çıkanlar

- **60–80 m'de hata %27 (KITTI) ve %23 (Argoverse 2) azalıyor.** Eğitimsiz Aşama 1, öğrenmede kullanılmamış 500'er karede ölçüldü.
- **LiDAR'sız, LiDAR'a yakın.** 60–80 m'de yalnız ölçekli kalibrasyon ile LiDAR üst sınırı arasındaki farkın KITTI'de %60'ı, Argoverse 2'de %72'si kapanıyor.
- **Büyük yanılgılar yarıya iniyor.** 60–80 m'de hatası %50'yi aşan nokta oranı KITTI'de 0,241 → 0,123, Argoverse 2'de 0,207 → 0,129.
- **Başka kameraya taşınıyor.** KITTI'de öğrenilen model, hiç ayarlanmadan Argoverse 2'de 20–80 m'de %7–21 daha iyi.

## Problem

120 km/sa hızda 1,5 s tepki süresi ve 6 m/s² frenle durma mesafesi yaklaşık 143 m. Tek kameralı derinlik modelleri ise tam bu uzaklıkta en çok hatayı yapıyor: göreli modeller ölçeği bilmiyor, metrik modellerin hatası mesafeyle büyüyor. Uzak bir aracın 60 m mi 90 m mi olduğu, fren kararını doğrudan değiştiriyor.

## Fikir: kameranın kendi metrik ipuçları

Yol sahnesi, ölçüsü bilinen nesnelerle dolu. Kamera yüksekliği ve odak uzaklığı biliniyorsa her biri tek başına metrik bir mesafe verir:

| Çapa | Formül | Ne zaman güçlü |
|---|---|---|
| **A** · temas noktası | `Z = f·h / (v_alt − v_ufuk)` | yakın ve orta mesafe; ufuk (eğim) doğruysa |
| **B** · şerit genişliği | `Z = f·W_şerit / w_px` | düz yol, görünür şerit |
| **C** · araç genişliği | `Z = f·W_araç / w_px` | arkadan görünen araçlar; eğimden bağımsız |
| **D** · kesikli çizgi | ufuk ve eğim kestirimi | çevrimiçi kalibrasyon |

Her çapa bir belirsizlikle (σ) birlikte üretilir. C çapaları aynı zamanda ufuk satırını, yani kameranın anlık eğimini verir.

<p align="center"><img src="docs/figures/01_genel_mimari.png" width="820" alt="Genel mimari"></p>
<p align="center"><img src="docs/figures/02_capa_uretimi.png" width="820" alt="Çapa üretimi"></p>

## İki aşama

**Aşama 1 · eğitimsiz kalibrasyon.** Derinlik modeli (Depth Anything V2, göreli) her kare için bir ters-derinlik haritası `d` verir. Çapalardan kare başına iki sayı bulunur, `1/Z = s·d + t`, ve bütün harita metriğe çevrilir. Uydurma, çapa belirsizlikleriyle ağırlıklı ve Huber ile sağlamlaştırılmış. Son hâli üç ek içeriyor:

1. **Gerçekçi çapa belirsizlikleri:** σ, LiDAR'a göre ölçülen hatadan (tür × mesafe) öğrenilir.
2. **Kaydırma terimi için öğrenilmiş önsel:** `t/s` veriden öğrenilen bir dağılıma çekilir; çapalar t'yi belirleyemediğinde kalibrasyon kendiliğinden yalnız ölçeğe yaklaşır.
3. **Zayıf piksel desteğinin atılması:** ufka çok yakın temas noktaları ve çok dar kutular kullanılmaz.

<p align="center"><img src="docs/figures/03_asama1.png" width="760" alt="Aşama 1"></p>

**Aşama 2 · öğrenmeli füzyon (planlandı).** Çapalar seyrek bir haritaya dönüştürülür ve kısmi evrişimli bir kodlayıcıyla dondurulmuş modelin DPT katmanlarına sıfırdan başlayan füzyonla eklenir. Ağ, piksel başına bir düzeltme ve bir belirsizlik çıkarır. Amaç, Aşama 1'in iki sayıyla düzeltemediği uzak mesafe sıkışmasını gidermek.

<p align="center"><img src="docs/figures/04_asama2.png" width="760" alt="Aşama 2"></p>

## Sonuçlar (Aşama 1)

<p align="center"><img src="docs/figures/08_stage1_sonuclar.png" width="820" alt="Aşama 1 sonuçları"></p>

AbsRel, yol + nesne bölgesi, öğrenmede kullanılmamış 500'er kare (düşük = iyi):

| Veri seti | Yöntem | 0–20 | 20–40 | 40–60 | 60–80 | 80–120 | 120–250 |
|---|---|---|---|---|---|---|---|
| KITTI | Yalnız ölçek | **0,176** | 0,221 | 0,272 | 0,349 | – | – |
| KITTI | **Öğrenilmiş** | 0,181 | **0,203** | **0,231** | **0,254** | – | – |
| KITTI | *LiDAR üst sınırı* | *0,081* | *0,123* | *0,165* | *0,190* | – | – |
| Argoverse 2 | Yalnız ölçek | 0,208 | 0,226 | 0,266 | 0,328 | 0,371 | 0,360 |
| Argoverse 2 | **Öğrenilmiş** | 0,208 | **0,203** | **0,220** | **0,252** | **0,291** | **0,351** |
| Argoverse 2 | *LiDAR üst sınırı* | *0,151* | *0,163* | *0,200* | *0,223* | *0,257* | *0,281* |

**Protokol.** Hata modelleri her veri setinin `seed 0` ile seçilen 500 karesinden öğrenildi, sonuçlar `seed 1` ile seçilen ve öğrenmede kullanılmamış 500 karede alındı. Tahminler 1–250 m'ye kırpıldı. Ufkun üstündeki LiDAR noktaları (dal, tel, direk) ana tabloya alınmadı; derinlik modeli bu ince yapıların arasını gökyüzü sandığı için ortalamayı anlamsız biçimde büyütüyorlar. *LiDAR üst sınırı*, aynı iki sayının 300 LiDAR noktasından bulunduğu durumdur: iki sayılık kalibrasyonun ulaşabileceği tavan.

Her parçanın katkısı ([`docs/results/stage1_ablasyon.csv`](docs/results/stage1_ablasyon.csv), KITTI, iki yarı):

| Adım | 20–40 | 40–60 | 60–80 |
|---|---|---|---|
| Yalnız ölçek | 0,290 / 0,268 | 0,377 / 0,327 | 0,431 / 0,411 |
| + zayıf piksel desteği atıldı | 0,257 / 0,243 | 0,343 / 0,310 | 0,403 / 0,389 |
| + öğrenilmiş t/s önseli | 0,240 / 0,219 | 0,334 / 0,267 | 0,351 / 0,308 |
| + gerçekçi σ (öğrenilmiş kalibrasyon) | **0,221 / 0,204** | **0,251 / 0,225** | **0,259 / 0,243** |

*(Bu tablo tahmin kırpma ve bölge ayrımı eklenmeden önce, tüm noktalarla hesaplandı.)*

### Gerçek karede

<table>
<tr>
<td width="50%"><img src="docs/figures/05_kitti_capalar.png" alt="KITTI karesinde çapalar"></td>
<td width="50%"><img src="docs/figures/06_kitti_asama1.png" alt="KITTI karesinde Aşama 1"></td>
</tr>
<tr>
<td align="center"><sub>Kamera çapaları ve LiDAR karşılaştırması</sub></td>
<td align="center"><sub>Göreli çıktı, metrik derinlik ve bant hataları</sub></td>
</tr>
</table>

## Sınırlamalar

- **120 m ötesi:** Argoverse 2'de 120–250 m'de kazanç yok denecek kadar az (0,351 vs 0,360), δ<1,25 daha kötü.
- **Uzak kısa tahmin ediliyor:** tahmin/LiDAR oranı 60–80 m'de KITTI'de 0,88, Argoverse 2'de 120 m ötesinde 0,66. İki sayılık kalibrasyon göreli modelin uzağı sıkıştırmasını düzeltemiyor (Aşama 2'nin hedefi).
- **Yakın bant:** 0–20 m'de kazanç yok; KITTI'de %3 kötüleşme.
- **Bölgeye bağlı ayar:** binek araç genişliği önseli Avrupa'da 1,8 m, ABD'de 2,0 m (`--car-width`). Hata modeli veri setine göre öğreniliyor.
- **Kapsam:** tek taban model (Depth Anything V2 Base) ve tek tespit modeli (YOLO11s) denendi. KITTI LiDAR'ı ~80 m'de bittiği için 80 m ötesi yalnız Argoverse 2'den.

## Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # RTX 50 serisi için CUDA 12.8
pip install -r requirements.txt
```

## Veri (≈200 GB'a sığan plan)

Ham veriler repoda değil. İndirici her setten yalnız gereken kısmı alır, LiDAR'ı görüntüye izdüşürüp kare başına küçük bir `.npz` yazar ve ham dosyaları siler:

```bash
python scripts/selfanchor_data.py --root data kitti vkitti
python scripts/selfanchor_data.py --root data av2 --av2-logs 300
python scripts/selfanchor_data.py --root data manual        # elle indirilecekler
```

| Set | Rol | Diskte |
|---|---|---|
| KITTI 3D Object | geliştirme ve değerlendirme | ~13 GB |
| Argoverse 2 Sensor (300 log, ön kamera + LiDAR, 5 Hz) | değerlendirme | birkaç GB |
| Virtual KITTI 2 (RGB + derinlik) | sağlama | ~7 GB |
| ZOD, KITScenes, TruckDrive, TSTTC, 2T2S | eğitim çeşitliliği ve uzak test | sırada |

## Değerlendirme

```bash
# KITTI, öğrenmede kullanılmamış kareler
python scripts/stage1_eval.py --root data --dataset kitti --n 500 --seed 1 \
    --error-model configs/error_model_kitti.json --exclude results/<seed0_klasörü>/frames.csv

# Argoverse 2
python scripts/stage1_eval.py --root data --dataset av2 --n 500 --seed 1 --car-width 2.0 \
    --error-model configs/error_model_av2.json --exclude results/<seed0_klasörü>/frames.csv

# Göz kontrolü (çapalar, ufuk, şerit ve kalibre edilmiş derinlik görselleri)
python scripts/stage1_eval.py --root data --dataset kitti --n 30 --vis 30
```

Her çalıştırma `results/stage1_<veri>_<zaman>/` altına `summary.txt`, `bands.csv`, `bands_yol.csv`, `anchors.csv`, `frames.csv` ve `dump/` yazar. `dump/` klasörü kalibrasyon yöntemlerini GPU'suz, model çalıştırmadan yeniden denemeye yeter.

## Proje yapısı

```
selfanchor/
├── scripts/
│   ├── selfanchor_data.py      # indir → işle → sil (KITTI, VKITTI 2, AV2, ZOD, KITScenes, TruckDrive)
│   └── stage1_eval.py          # Aşama 1: çapalar, kalibrasyon, LiDAR'a karşı bant bant değerlendirme
├── configs/
│   ├── error_model_kitti.json  # öğrenilmiş σ tablosu ve t/s önseli (KITTI)
│   └── error_model_av2.json    # aynısı, Argoverse 2 (araç genişliği 2,0 m)
├── docs/
│   ├── figures/                # README görselleri
│   └── results/                # ablasyon ve karşılaştırma tabloları
├── data/                       # (git dışı) işlenmiş veri
└── results/                    # (git dışı) çalıştırma çıktıları
```

## Yol haritası

- [x] Çapa üretimi (A, B, C) ve çevrimiçi ufuk kestirimi
- [x] 200 GB'lık veri hattı (indir → işle → sil)
- [x] Aşama 1: eğitimsiz kalibrasyon, öğrenilmiş hata modeli
- [x] KITTI ve Argoverse 2'de görülmemiş karelerle değerlendirme
- [ ] Aşama 2: çapa kodlayıcı + sıfırdan başlayan füzyon + belirsizlik başlığı
- [ ] Uzak test: KITScenes (400 m'ye kadar), TruckDrive (1.000 m'ye kadar 2B)
- [ ] Çarpışmaya kalan süre (TTC) ve gerçek zamanlı çalışma

## Veri lisansları ve atıf

Bu repo hiçbir veri seti içermez. Görsellerdeki kareler KITTI'den (CC BY-NC-SA 3.0) gelir. Argoverse 2 CC BY-NC-SA 4.0, Virtual KITTI 2 CC BY-NC-SA 3.0 lisanslıdır; çoğu yalnız ticari olmayan kullanım içindir. Her veri setinin koşullarını kendi sitesinde okuyup kabul etmek kullanıcıya aittir.

## Kaynaklar

- Yang ve ark., *Depth Anything V2*, NeurIPS 2024 — [arXiv:2406.09414](https://arxiv.org/abs/2406.09414)
- Geiger, Lenz, Urtasun, *Are we ready for autonomous driving? The KITTI vision benchmark suite*, CVPR 2012 — [doi:10.1109/CVPR.2012.6248074](https://doi.org/10.1109/CVPR.2012.6248074)
- Wilson ve ark., *Argoverse 2: Next Generation Datasets for Self-Driving Perception and Forecasting*, NeurIPS 2021 — [arXiv:2301.00493](https://arxiv.org/abs/2301.00493)
- Cabon, Murray, Humenberger, *Virtual KITTI 2* — [arXiv:2001.10773](https://arxiv.org/abs/2001.10773)
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
