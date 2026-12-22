# SelfAnchor — Claude için proje notları

## Proje
Tek kameralı derinlikte uzak mesafe hatasını, kameranın kendi ürettiği metrik çapalarla düzelten araştırma projesi.
Dondurulmuş bir derinlik temel modeli (Depth Anything V2 Base, göreli) + kameradan çapalar:
- **A** temas noktası: `Z = f·h / (v_alt − v_ufuk)`
- **B** şerit genişliği: `Z = f·W_şerit / w_px` (KITTI'de ~3,6 m)
- **C** araç genişliği: `Z = f·W_araç / w_px` (Avrupa 1,8 m, ABD 2,0 m)
- Ufuk satırı: C çapalarının ima ettiği ufuk → şerit kaçış noktası → cy

**Aşama 1 (bitti):** kare başına `1/Z = s·d + t`, ağırlıklı Huber; öğrenilmiş σ tablosu, t/s önseli, piksel desteği kuralı (`configs/error_model_*.json`).
**Aşama 2 (sıradaki iş):** çapa haritası → kısmi evrişimli kodlayıcı → DPT katmanlarına sıfırdan başlayan füzyon (`F' = F + ZeroConv([F, A])`), çıktılar Δ ve log σ; kayıp: Laplace NLL + çapa tutarlılığı (Huber) + kenar duyarlı düzgünlük.

## Dosyalar
- `scripts/selfanchor_data.py` — veriyi indirip `data/` altına kare başına `.npz` (u, v uint16; z float16; K; hw; img) olarak yazar, ham dosyaları siler.
- `scripts/stage1_eval.py` — Aşama 1 değerlendirmesi; `results/stage1_<veri>_<zaman>/` altına summary.txt, csv'ler ve `dump/` yazar.
- `configs/` — öğrenilmiş hata modelleri. `docs/figures/` — README görselleri. `docs/results/` — ablasyon tabloları.

## Çalışma ortamı
- Windows, PowerShell, `.venv`; GPU RTX 5050 Laptop (8 GB VRAM) → PyTorch CUDA 12.8 derlemesi (`--index-url https://download.pytorch.org/whl/cu128`).
- Disk sınırı ~200 GB: büyük ham veriyi asla tutma; "indir → işle → sil" ilkesine uy.
- `data/` ve `results/` git dışında; bunları commit'leme. Model ağırlıkları (`*.pt`, `*.onnx`) da commit'lenmez.

## Değerlendirme kuralları (değiştirme)
- Tahminler 1–250 m'ye kırpılır; ana tablo "yol + nesne bölgesi" (ufkun en çok görüntü yüksekliğinin %2'si üstüne kadar).
- Hata modeli `seed 0` karelerinden öğrenilir, sonuç `seed 1` ve `--exclude` ile öğrenmede kullanılmamış karelerde alınır.
- Bantlar: 0–20, 20–40, 40–60, 60–80, 80–120, 120–250 m. Karşılaştırma satırları: yalniz_olcek, ogrenilmis, lidar_ust_sinir.

## Bilinen sınırlamalar
120 m ötesinde kazanç yok; uzak kısa tahmin ediliyor (oran 0,66–0,88); 0–20 m'de kazanç yok. Aşama 2 bu boşluklar için.

## Dil ve üslup
Kod yorumları, çıktılar ve dokümanlar Türkçe. Değişkenlerde ASCII (ğ, ş, ı yok).
