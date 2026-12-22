#!/usr/bin/env python3
"""
SelfAnchor — Aşama 1 değerlendirmesi (eğitimsiz).

Her kare için:
  1) Depth Anything V2 (göreli) ile ters-derinlik haritası d çıkarır.
  2) YOLO ile araç/yaya bulur (tam kare + ufuk bandında büyütülmüş karolar).
  3) Kameradan metrik çapalar üretir:
       A  temas noktası   Z = f·h / (v_alt − v_ufuk)
       B  şerit genişliği Z = f·W_şerit / w_px
       C  araç genişliği  Z = f·W_araç / w_px  (yalnız arkadan görünen araçlar)
     Ufuk satırı: C çapalarının ima ettiği ufuk (≥2 varsa), yoksa şerit kaçış noktası,
     yoksa cy.
  4) Kare başına iki sayı bulur: 1/Z = s·d + t  (ağırlıklı Huber, çapa belirsizlikleriyle)
  5) Sonucu LiDAR ile karşılaştırır, mesafe bantlarına göre tablo yazar.

Karşılaştırma satırları:
  yalniz_olcek     çapalarla, yalnız s (t = 0)
  olcek_kaydirma   çapalarla, s ve t           <- Aşama 1'in kendisi
  kosullu          s+t yalnız çapalar geniş bir mesafe aralığına yayılmışsa (en uzak/en yakın >= 3),
                   yoksa yalnız s  — dar aralıktan uzağa uzatılan doğru patlar
  oncelikli        s+t, ama t/s sıfıra doğru çekilir (önsel genişlik 0,5); çapalar t'yi
                   belirleyemiyorsa kendiliğinden yalnız-ölçeğe yaklaşır
  ogrenilmis       --error-model verilirse: çapa belirsizlikleri ve t/s önseli veriden öğrenilmiş
                   (error_model_kitti.json), piksel desteği zayıf (~80 m ötesi) çapalar atılır
  lidar_ust_sinir  aynı iki sayı, 300 LiDAR noktasından (kameranın ulaşabileceği tavan)

ÖNERİLEN DEĞERLENDİRME (öğrenme kareleri dışında):
  python scripts/stage1_eval.py --root data --dataset kitti --n 500 --seed 1 \
         --error-model configs/error_model_kitti.json --exclude results/<önceki_çalıştırma>/frames.csv

dump/ klasörü her kare için çapaları (göreli derinlikleriyle) ve bir LiDAR örneğini saklar:
kalibrasyon yöntemleri GPU'suz, model çalıştırmadan yeniden denenebilir.

KURULUM (RTX 50 serisi CUDA 12.8 derlemesi ister):
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install ultralytics transformers opencv-python pandas

KULLANIM
  python scripts/stage1_eval.py --root data --dataset kitti --n 500
  python scripts/stage1_eval.py --root data --dataset av2   --n 1000
  python scripts/stage1_eval.py --root data --dataset kitti --n 30 --vis 30     # göz kontrolü

ÇIKTI: results/stage1_<veri>_<zaman>/
  bands.csv    yöntem × mesafe bandı: AbsRel, δ<1.25, medyan oran, nokta sayısı
  anchors.csv  her çapa: türü, Z, σ, LiDAR referansı, hata %, Huber ağırlığı
  frames.csv   her kare: çapa sayıları, ufuk kaynağı, s, t
  summary.txt  okunabilir özet
  vis/         --vis verildiyse kontrol görselleri
"""
import argparse
import glob
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

BANDS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 120), (120, 250)]
ZMIN, ZMAX = 1.0, 250.0     # tahmin kırpma sınırları (standart değerlendirme protokolü)
ROAD_MARGIN = 0.02          # "yol" bölgesi: ufkun en fazla görüntü yüksekliğinin %2'si üstüne kadar
METHODS = ["yalniz_olcek", "olcek_kaydirma", "kosullu", "oncelikli", "ogrenilmis", "lidar_ust_sinir"]
SPAN_MIN = 3.0      # kosullu: t yalnız çapalar en az bu oranda bir mesafe aralığına yayılınca tahmin edilir
TAU = 0.5          # oncelikli: t/s için sıfır merkezli önsel dağılımın genişliği (göreli derinlik birimi)
NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
# YOLO "truck" sınıfı kamyonet, panelvan ve römorku da kapsar: genişlik belirsizliği büyük tutulur
WIDTH_PRIOR = {"car": (1.8, 0.12), "truck": (2.3, 0.35), "bus": (2.55, 0.1)}
DS_CFG = {  # kamera yüksekliği (m) ve kaputun kapladığı alt pay
    "kitti": dict(h=1.65, hood=0.0),
    "av2": dict(h=None, hood=0.12),   # h her log için LiDAR zemin düzleminden bir kez ölçülür
}


# --------------------------------------------------------------------------- #
# Veri
# --------------------------------------------------------------------------- #
def load_frame(npz_path):
    d = np.load(npz_path)
    img_path = (Path(npz_path).parent / str(d["img"])).resolve()
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    K = d["K"].astype(np.float64)
    return dict(img=img, K=K, u=d["u"].astype(np.float64), v=d["v"].astype(np.float64),
                z=d["z"].astype(np.float64), path=str(npz_path))


def list_frames(root, dataset, n, seed, exclude=()):
    if dataset == "kitti":
        files = sorted(glob.glob(str(Path(root) / "kitti" / "points" / "training" / "*.npz")))
    else:
        files = sorted(glob.glob(str(Path(root) / "av2" / "*" / "*" / "*.npz")))
    if not files:
        raise SystemExit(f"{root} altında {dataset} karesi bulunamadı")
    random.Random(seed).shuffle(files)
    ex = set(exclude)
    files = [f for f in files if (Path(f).parent.name, Path(f).stem) not in ex]
    return files[:n]


def ransac_ground_height(P, rng, iters=300, thr=0.08):
    """Kamera çerçevesinde (y aşağı) zemin düzlemi -> kamera yüksekliği."""
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn
        if abs(n[1]) < 0.9:          # düzlem yataya yakın olmalı
            continue
        inl = np.abs(P @ n - n @ a) < thr
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    if best is None or best_n < 50:
        return np.nan
    Q = P[best]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][-1]
    return float(abs(n @ c))


def av2_cam_height(log_dir, rng, n_frames=8):
    """Kalibrasyon sabiti: log başına bir kez, birkaç karenin LiDAR zemin noktalarından."""
    cache = Path(log_dir) / "cam_height.json"
    if cache.exists():
        return json.loads(cache.read_text())["h"]
    files = sorted(Path(log_dir).glob("*.npz"))
    hs = []
    for f in files[:: max(1, len(files) // n_frames)][:n_frames]:
        d = np.load(f)
        K = d["K"]
        u, v, z = d["u"].astype(float), d["v"].astype(float), d["z"].astype(float)
        X, Y = (u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1]
        m = (z > 4) & (z < 30) & (Y > 0.8) & (np.abs(X) < 6)
        if m.sum() > 200:
            hs.append(ransac_ground_height(np.c_[X[m], Y[m], z[m]], rng))
    h = float(np.nanmedian(hs)) if hs else 1.6
    cache.write_text(json.dumps(dict(h=h, n=len(hs))))
    return h


# --------------------------------------------------------------------------- #
# Modeller
# --------------------------------------------------------------------------- #
class Models:
    def __init__(self, det_weights, depth_id, device):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        from ultralytics import YOLO

        self.torch = torch
        self.device = device
        self.half = device.startswith("cuda")
        self.det = YOLO(det_weights)
        self.proc = AutoImageProcessor.from_pretrained(depth_id)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(depth_id).to(device).eval()
        if self.half:
            self.depth_model.half()

    def depth(self, img_bgr):
        torch = self.torch
        H, W = img_bgr.shape[:2]
        x = self.proc(images=img_bgr[:, :, ::-1].copy(), return_tensors="pt")["pixel_values"].to(self.device)
        with torch.inference_mode():
            p = self.depth_model(pixel_values=x.half() if self.half else x).predicted_depth
            p = torch.nn.functional.interpolate(p[:, None].float(), size=(H, W), mode="bicubic", align_corners=False)
        return p[0, 0].cpu().numpy()          # göreli ters-derinlik (büyük = yakın)

    def _predict(self, crops, conf):
        res = self.det.predict(crops, imgsz=640, conf=conf, classes=list(NAMES), verbose=False,
                               device=self.device, half=self.half)
        out = []
        for r in res:
            b = r.boxes
            out.append((b.xyxy.cpu().numpy().astype(np.float64), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)))
        return out

    def detect(self, img, v_h, conf=0.25):
        return run_tiled_detection(img, v_h, lambda crops: self._predict(crops, conf), conf)


def box_ioa(a, b):
    """a kutusunun ne kadarı b'nin içinde (0..1)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def run_tiled_detection(img, v_h, predict, conf=0.25, edge=3):
    """Tam kare + ufuk bandında büyütülmüş karolar.
    predict(crops) -> her karo için (xyxy, skor, sınıf), karo koordinatlarında.
    Karo kenarına değen kutular atılır: kesik kutunun alt kenarı nesnenin temas noktası değildir."""
    H, W = img.shape[:2]
    rects = [(0, 0, W, H)]
    bh = int(0.27 * H)
    y0 = int(np.clip(v_h - 0.10 * H, 0, H - bh))
    tw = min(int(3.5 * bh), int(0.6 * W))
    xs = list(range(0, max(1, W - tw) + 1, max(1, int(tw * 0.6))))
    if xs[-1] + tw < W:
        xs.append(W - tw)
    rects += [(x0, y0, x0 + tw, y0 + bh) for x0 in xs]
    crops = [img[r[1]:r[3], r[0]:r[2]] for r in rects]
    B, S, C, FULL = [], [], [], []
    for k, ((xy, s, c), (rx0, ry0, rx1, ry1)) in enumerate(zip(predict(crops), rects)):
        if len(xy) == 0:
            continue
        xy = xy.copy()
        if k > 0:
            cw, ch = rx1 - rx0, ry1 - ry0
            cut = np.zeros(len(xy), bool)
            if rx0 > 0:
                cut |= xy[:, 0] < edge
            if rx1 < W:
                cut |= xy[:, 2] > cw - edge
            if ry0 > 0:
                cut |= xy[:, 1] < edge
            if ry1 < H:
                cut |= xy[:, 3] > ch - edge
            xy, s, c = xy[~cut], s[~cut], c[~cut]
            if len(xy) == 0:
                continue
        xy[:, [0, 2]] += rx0
        xy[:, [1, 3]] += ry0
        B.append(xy)
        S.append(s)
        C.append(c)
        FULL.append(np.full(len(xy), k == 0))
    if not B:
        return []
    B, S, C, FULL = np.vstack(B), np.concatenate(S), np.concatenate(C), np.concatenate(FULL)
    keep = np.array(cv2.dnn.NMSBoxes([[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in B],
                                     S.tolist(), conf, 0.4)).reshape(-1)
    keep = sorted(keep, key=lambda i: -S[i])
    final = []
    for i in keep:     # aynı nesnenin parçası olan daha küçük kutuyu at
        if any(box_ioa(B[i], B[j]) > 0.85 and (B[j][2] - B[j][0]) * (B[j][3] - B[j][1]) >
               (B[i][2] - B[i][0]) * (B[i][3] - B[i][1]) and NAMES[C[i]] == NAMES[C[j]] for j in final):
            continue
        final.append(i)
    return [dict(cls=NAMES[int(C[i])], score=float(S[i]), box=[float(t) for t in B[i]], tile=not bool(FULL[i]))
            for i in final]


# --------------------------------------------------------------------------- #
# Çapalar
# --------------------------------------------------------------------------- #
def detect_lanes(img, K, v_h, hood):
    """Klasik şerit çizgisi bulucu. Dönüş: (sol_doğru, sağ_doğru, kaçış_noktası) ya da None."""
    H, W = img.shape[:2]
    cx = K[0, 2]
    top, bottom = int(v_h + 0.03 * H), int(H * (1 - hood)) - 1
    if bottom - top < 20:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    roi = np.zeros_like(gray)
    poly = np.array([[0.02 * W, bottom], [cx - 0.10 * W, top], [cx + 0.10 * W, top], [0.98 * W, bottom]], np.int32)
    cv2.fillPoly(roi, [poly], 255)
    kw = max(9, W // 50)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3)))
    bright = max(100.0, float(np.percentile(gray[roi > 0], 75)))
    mask = ((th > 30) & (gray > bright) & (roi > 0)).astype(np.uint8) * 255
    segs = cv2.HoughLinesP(mask, 1, np.pi / 180, 25, minLineLength=max(10, int(0.03 * H)), maxLineGap=int(0.06 * H))
    if segs is None:
        return None
    segs = segs.reshape(-1, 4).astype(float)
    ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0]))
    mx = (segs[:, 0] + segs[:, 2]) / 2
    L = segs[(ang < -20) & (ang > -80) & (mx < cx)]
    R = segs[(ang > 20) & (ang < 80) & (mx > cx)]
    if len(L) < 2 or len(R) < 2:
        return None

    def fit(sg):
        p = np.vstack([sg[:, :2], sg[:, 2:]]).astype(np.float32)
        return cv2.fitLine(p, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel().astype(float), float(p[:, 1].min())

    (fl, ytl), (fr, ytr) = fit(L), fit(R)
    try:
        tt = np.linalg.solve(np.array([[fl[0], -fr[0]], [fl[1], -fr[1]]]), np.array([fr[2] - fl[2], fr[3] - fl[3]]))
    except np.linalg.LinAlgError:
        return None
    vp = (fl[2] + tt[0] * fl[0], fl[3] + tt[0] * fl[1])
    if abs(vp[1] - v_h) > 0.08 * H or abs(vp[0] - cx) > 0.25 * W:
        return None
    return fl, fr, vp, max(ytl, ytr), bottom


def lane_x(line, v):
    return line[2] + (v - line[3]) * line[0] / line[1]


ASPECT_REAR = {"car": (0.85, 1.6), "truck": (0.5, 1.3), "bus": (0.5, 1.3)}   # arkadan görünüş w/h


def nearer_cover(i, boxes):
    """i kutusunun, ondan daha yakın (alt kenarı daha aşağıda) kutularca kapanan payı
    ve alt kenarının kapanıp kapanmadığı."""
    x0, y0, x1, y1 = boxes[i]
    w = x1 - x0
    cover, bottom_hidden = 0.0, False
    for j, (a0, b0, a1, b1) in enumerate(boxes):
        if j == i or b1 <= y1 + 3:
            continue
        cover = max(cover, box_ioa(boxes[i], boxes[j]))
        if min(x1, a1) - max(x0, a0) > 0.3 * w and b0 < y1:
            bottom_hidden = True
    return cover, bottom_hidden


def make_anchors(img, K, h, dets, lanes, v_h, hood, W_lane, sW_lane, pitch_sigma_deg=0.1, consistency=True):
    H, W = img.shape[:2]
    f = K[0, 0]
    bottom_ok = H * (1 - hood) - 3
    boxes = [d["box"] for d in dets]
    A = []
    for i, d in enumerate(dets):
        x0, y0, x1, y1 = d["box"]
        if y1 > bottom_ok or x0 < 2 or x1 > W - 2:      # görüntü kenarında kesik kutu
            continue
        cover, bottom_hidden = nearer_cover(i, boxes)
        a_i = c_i = None
        dv = y1 - v_h
        if dv > 2 and not bottom_hidden:                # temas noktası görünüyor olmalı
            Z = f * h / dv
            s = (Z / h) * np.sqrt((1 / f) ** 2 + np.deg2rad(pitch_sigma_deg) ** 2) * Z
            a_i = dict(kind="A", obj=d["cls"], u=(x0 + x1) / 2, v=y1, Z=Z, sigma=s, box=d["box"], dv=dv)
        asp = (x1 - x0) / max(y1 - y0, 1)
        if d["cls"] in WIDTH_PRIOR and ASPECT_REAR[d["cls"]][0] <= asp <= ASPECT_REAR[d["cls"]][1] and cover < 0.10:
            Wm, sW = WIDTH_PRIOR[d["cls"]]
            w = x1 - x0
            Z = f * Wm / w
            s = np.sqrt((sW / Wm) ** 2 + (1.0 / w) ** 2) * Z
            c_i = dict(kind="C", obj=d["cls"], u=(x0 + x1) / 2, v=(y0 + y1) / 2, Z=Z, sigma=s, box=d["box"],
                       vh_implied=y1 - f * h / Z, wpx=w)
        if consistency and a_i and c_i and abs(np.log(a_i["Z"] / c_i["Z"])) > np.log(1.35):
            # aynı nesne için iki çapa çelişiyor: göreli belirsizliği büyük olanı bırak
            if a_i["sigma"] / a_i["Z"] > c_i["sigma"] / c_i["Z"]:
                a_i = None
            else:
                c_i = None
        A += [a for a in (a_i, c_i) if a]
    if lanes is not None:
        fl, fr, _, ytop, bot = lanes
        B = []
        for Zt in (8, 12, 16, 22, 30, 40, 55, 75, 100):
            v = v_h + f * h / Zt
            if v < ytop - 0.02 * H or v > bot:
                continue
            wpx = lane_x(fr, v) - lane_x(fl, v)
            if wpx < 12:
                continue
            W_impl = wpx * h / (v - v_h)            # zemin geometrisinin ima ettiği şerit genişliği
            if not 2.2 < W_impl < 5.0:
                continue
            Z = f * W_lane / wpx
            s = np.sqrt((sW_lane / W_lane) ** 2 + (1.5 / wpx) ** 2) * Z
            B.append(dict(kind="B", obj="lane", u=float((lane_x(fl, v) + lane_x(fr, v)) / 2), v=float(v), Z=Z,
                          sigma=s, xl=float(lane_x(fl, v)), xr=float(lane_x(fr, v)), W_impl=W_impl, wpx=wpx))
        if len(B) >= 2:          # tek satırlık şerit güvenilmez
            A += B
    return A


def lidar_ref(a, lu, lv, lz):
    """Çapanın LiDAR karşılığı: kutuda en yakın yarının medyanı / şerit satırında orta bölge."""
    if a["kind"] in ("A", "C"):
        x0, y0, x1, y1 = a["box"]
        s = (lu >= x0) & (lu <= x1) & (lv >= y0) & (lv <= y1)
        zz = np.sort(lz[s])
        return (float(np.median(zz[: max(1, len(zz) // 2)])), int(len(zz))) if len(zz) else (np.nan, 0)
    w = a["xr"] - a["xl"]
    s = (np.abs(lv - a["v"]) <= 2) & (lu > a["xl"] + 0.15 * w) & (lu < a["xr"] - 0.15 * w)
    return (float(np.median(lz[s])), int(s.sum())) if s.sum() else (np.nan, 0)


# --------------------------------------------------------------------------- #
# Kalibrasyon ve ölçüm
# --------------------------------------------------------------------------- #
def huber_lin(X, y, s, d=1.345, it=50, prior=None):
    """Ağırlıklı Huber IRLS. prior=(P, p, sp): ek gözlem satırları P·beta ≈ p ± sp (Huber'e girmez)."""
    w = np.ones(len(y))
    beta = None
    for _ in range(it):
        Wt = w / s ** 2
        M, r = X.T @ (X * Wt[:, None]), X.T @ (Wt * y)
        if prior is not None:
            P, p, sp = prior
            M = M + P.T @ (P / sp[:, None] ** 2)
            r = r + P.T @ (p / sp ** 2)
        try:
            beta = np.linalg.solve(M, r)
        except np.linalg.LinAlgError:
            return None, w
        r = np.abs(y - X @ beta) / s
        w = np.minimum(1, d / np.maximum(r, 1e-9))
    return beta, w


def sample_disp(disp, a, rad=2):
    H, W = disp.shape
    uu = int(round(a["u"]))
    vv = int(round(a["v"])) - (2 if a["kind"] == "A" else 0)
    uu, vv = min(max(uu, 0), W - 1), min(max(vv, 0), H - 1)
    return float(np.median(disp[max(vv - rad, 0):vv + rad + 1, max(uu - rad, 0):uu + rad + 1]))


def calibrate(disp, anchors, lu, lv, lz, rng):
    fits, meta = {}, dict(span=np.nan)
    if anchors:
        dA = np.array([sample_disp(disp, a) for a in anchors])
        iz = np.array([1 / a["Z"] for a in anchors])
        siz = np.array([a["sigma"] / a["Z"] ** 2 for a in anchors])
        for a, dd in zip(anchors, dA):
            a["disp"] = dd
        b1, w1 = huber_lin(dA[:, None], iz, siz)
        if b1 is not None and b1[0] > 0:
            fits["yalniz_olcek"] = (float(b1[0]), 0.0)
            ok = w1 > 0.5
            zs = np.array([a["Z"] for a in anchors])[ok]
            meta["span"] = float(zs.max() / zs.min()) if len(zs) else np.nan
        if len(anchors) >= 3 and np.ptp(dA) > 1e-6:     # 2 çapayla 2 bilinmeyen: aykırıyı ayıklayacak yedek yok
            X = np.c_[dA, np.ones_like(dA)]
            b2, w2 = huber_lin(X, iz, siz)
            if b2 is not None and b2[0] > 0:
                fits["olcek_kaydirma"] = (float(b2[0]), float(b2[1]))
                for a, w in zip(anchors, w2):
                    a["huber_w"] = float(w)
            if "yalniz_olcek" in fits:
                s0 = fits["yalniz_olcek"][0]
                b3, _ = huber_lin(X, iz, siz, prior=(np.array([[0.0, 1.0]]), np.array([0.0]), np.array([TAU * s0])))
                if b3 is not None and b3[0] > 0:
                    fits["oncelikli"] = (float(b3[0]), float(b3[1]))
        for m in ("olcek_kaydirma", "oncelikli"):
            if m not in fits and "yalniz_olcek" in fits:
                fits[m] = fits["yalniz_olcek"]                    # < 3 çapa: kaydırmasız
        if "olcek_kaydirma" in fits:
            wide = np.isfinite(meta["span"]) and meta["span"] >= SPAN_MIN
            fits["kosullu"] = fits["olcek_kaydirma"] if wide else fits["yalniz_olcek"]
    li = rng.choice(len(lz), min(300, len(lz)), replace=False)
    dL = disp[lv[li].astype(int), lu[li].astype(int)]
    bL, _ = huber_lin(np.c_[dL, np.ones_like(dL)], 1 / lz[li], 0.03 / lz[li])
    if bL is not None:
        fits["lidar_ust_sinir"] = (float(bL[0]), float(bL[1]))
    return fits, meta


def calibrate_learned(anchors, model):
    """Öğrenilmiş hata modeliyle kalibrasyon: gerçekçi σ, zayıf piksel desteğinin atılması, t/s önseli."""
    px, ed, sg = model["piksel_alt_sinir"], model["kutular_m"], model["sigma_goreli"]
    rows = []
    for a in anchors:
        if not np.isfinite(a.get("disp", np.nan)):
            continue
        if a["kind"] == "A" and a["dv"] < px["A_ufuk_alti_px"]:
            continue
        if a["kind"] in ("B", "C") and a["wpx"] < px[f'{a["kind"]}_genislik_px']:
            continue
        i = int(np.clip(np.searchsorted(ed, a["Z"], side="left") - 1, 0, len(ed) - 2))
        rows.append((a["disp"], a["Z"], max(sg[a["kind"]][i], 0.05) * a["Z"]))
    if not rows:
        return None
    D, Z, S = (np.array(c, float) for c in zip(*rows))
    iz, siz = 1 / Z, S / Z ** 2
    b1, _ = huber_lin(D[:, None], iz, siz)
    if b1 is None or b1[0] <= 0:
        return None
    if len(Z) < 3 or np.ptp(D) <= 1e-6:
        return float(b1[0]), 0.0
    mu, sd = model["ts_onsel"]
    b, _ = huber_lin(np.c_[D, np.ones_like(D)], iz, siz,
                     prior=(np.array([[-mu, 1.0]]), np.array([0.0]), np.array([sd * b1[0]])))
    return (float(b[0]), float(b[1])) if b is not None and b[0] > 0 else (float(b1[0]), 0.0)


class BandStats:
    def __init__(self):
        self.acc = {m: {b: np.zeros(6) for b in BANDS} for m in METHODS}   # n, absrel, d1, logratio, invalid, aykiri

    def add(self, method, zp, zt, invalid):
        for b in BANDS:
            m = (zt >= b[0]) & (zt < b[1])
            if not m.any():
                continue
            r = zp[m] / zt[m]
            self.acc[method][b] += [m.sum(), np.abs(r - 1).sum(), (np.maximum(r, 1 / r) < 1.25).sum(),
                                    np.log(r).sum(), invalid[m].sum(), (np.abs(r - 1) > 0.5).sum()]

    def table(self):
        rows = []
        for m in METHODS:
            for b in BANDS:
                n, ar, d1, lr, inv, ay = self.acc[m][b]
                rows.append(dict(yontem=m, bant=f"{b[0]}-{b[1]}", n=int(n),
                                 absrel=ar / n if n else np.nan, delta1=d1 / n if n else np.nan,
                                 geo_oran=float(np.exp(lr / n)) if n else np.nan, gecersiz=int(inv),
                                 aykiri=ay / n if n else np.nan))
        return rows


# --------------------------------------------------------------------------- #
# Görsel
# --------------------------------------------------------------------------- #
def draw_vis(img, anchors, lanes, v_h, Zpred, out_path):
    H, W = img.shape[:2]
    a = img.copy()
    cv2.line(a, (0, int(v_h)), (W, int(v_h)), (0, 255, 255), 1)
    if lanes is not None:
        fl, fr, _, ytop, bot = lanes
        for ln in (fl, fr):
            cv2.line(a, (int(lane_x(ln, ytop)), int(ytop)), (int(lane_x(ln, bot)), int(bot)), (255, 255, 0), 2)
    col = {"A": (0, 165, 255), "B": (255, 255, 0), "C": (255, 0, 255)}
    for an in anchors:
        c = col[an["kind"]]
        if "box" in an:
            x0, y0, x1, y1 = map(int, an["box"])
            cv2.rectangle(a, (x0, y0), (x1, y1), c, 1)
        ref = an.get("lidar", np.nan)
        txt = f"{an['kind']} {an['Z']:.0f}" + ("" if not np.isfinite(ref) else f"/{ref:.0f}")
        cv2.circle(a, (int(an["u"]), int(an["v"])), 3, c, -1)
        cv2.putText(a, txt, (int(an["u"]) + 4, int(an["v"]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
    if Zpred is not None:
        inv = np.clip(1 / np.clip(Zpred, 1, 250), 1 / 250, 1)
        cm = cv2.applyColorMap((255 * (inv - inv.min()) / (np.ptp(inv) + 1e-9)).astype(np.uint8), cv2.COLORMAP_TURBO)
        a = np.concatenate([a, cm], axis=1 if H > W else 0)
    cv2.imwrite(str(out_path), a)


# --------------------------------------------------------------------------- #
# Ana döngü
# --------------------------------------------------------------------------- #
def process_frame(fr, models, h, hood, args, rng):
    img, K = fr["img"], fr["K"]
    H, W = img.shape[:2]
    lu, lv, lz = fr["u"], fr["v"], fr["z"]
    keep = lv < H * (1 - hood)
    lu, lv, lz = lu[keep], lv[keep], lz[keep]
    disp = models.depth(img)
    dets = models.detect(img, K[1, 2])
    # ufuk: C çapaları -> şerit kaçış noktası -> cy
    pre = make_anchors(img, K, h, dets, None, K[1, 2], hood, args.lane_width, args.lane_sigma, consistency=False)
    vhs = [a["vh_implied"] for a in pre if a["kind"] == "C" and a["obj"] == "car"]   # yalnız binek araçlar
    lanes = detect_lanes(img, K, K[1, 2], hood)
    if len(vhs) >= 2:
        v_h, src = float(np.median(vhs)), "C"
    elif lanes is not None:
        v_h, src = float(lanes[2][1]), "serit"
    else:
        v_h, src = float(K[1, 2]), "cy"
    if lanes is not None and src != "cy":
        lanes = detect_lanes(img, K, v_h, hood) or lanes
    anchors = [a for a in make_anchors(img, K, h, dets, lanes, v_h, hood, args.lane_width, args.lane_sigma)
               if 1.0 < a["Z"] < 400]
    for a in anchors:
        a["lidar"], a["n_lidar"] = lidar_ref(a, lu, lv, lz)
        a["err_pct"] = 100 * (a["Z"] - a["lidar"]) / a["lidar"] if np.isfinite(a["lidar"]) else np.nan
    fits, meta = calibrate(disp, anchors, lu, lv, lz, rng)
    if args.error_model is not None:
        fl = calibrate_learned(anchors, args.error_model)
        if fl is not None:
            fits["ogrenilmis"] = fl
    dpt = disp[lv.astype(int), lu.astype(int)]
    preds = {}
    for m, (s, t) in fits.items():
        inv = s * dpt + t
        invalid = inv <= 1 / ZMAX
        preds[m] = (np.clip(1 / np.maximum(inv, 1e-6), ZMIN, ZMAX), invalid)   # standart: [1, 250] m
    Zmap = None
    vis_m = "ogrenilmis" if "ogrenilmis" in fits else "olcek_kaydirma"
    if args.vis_left > 0 and vis_m in fits:
        s, t = fits[vis_m]
        Zmap = 1 / np.maximum(s * disp + t, 1e-3)
    # çevrimdışı deney için küçük döküm: çapalar (göreli derinlikleriyle) + LiDAR örneği
    far = np.where(lz >= 40)[0]
    near = np.where(lz < 40)[0]
    if args.dump_all:
        pick = np.arange(len(lz))
    else:
        pick = np.r_[far, rng.choice(near, min(len(near), 3000), replace=False)] if len(near) else far
    dump = dict(lz=lz[pick].astype(np.float32), ld=dpt[pick].astype(np.float32),
                lu=lu[pick].astype(np.uint16), lv=lv[pick].astype(np.uint16), hw=np.array([H, W], np.int32),
                K=K.astype(np.float32), v_h=np.float32(v_h), h=np.float32(h),
                aZ=np.array([a["Z"] for a in anchors], np.float32), aS=np.array([a["sigma"] for a in anchors], np.float32),
                aD=np.array([a.get("disp", np.nan) for a in anchors], np.float32),
                aL=np.array([a["lidar"] for a in anchors], np.float32),
                aK=np.array([a["kind"] for a in anchors]), aO=np.array([a["obj"] for a in anchors]))
    road = (lv - v_h) / H >= -ROAD_MARGIN      # ufkun üstündeki ağaç/tel/direk noktaları hariç
    return dict(anchors=anchors, fits=fits, meta=meta, preds=preds, lz=lz, v_h=v_h, src=src, lanes=lanes, road=road,
                n_det=len(dets), Zmap=Zmap, dump=dump)


def main():
    ap = argparse.ArgumentParser(description="SelfAnchor Aşama 1 değerlendirmesi")
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", required=True, choices=list(DS_CFG))
    ap.add_argument("--n", type=int, default=500, help="kaç kare (rastgele, tekrarlanabilir)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--det", default="yolo11s.pt", help="ultralytics ağırlığı (ilk seferde iner)")
    ap.add_argument("--depth", default="depth-anything/Depth-Anything-V2-Base-hf")
    ap.add_argument("--device", default=None, help="cuda / cpu (boşsa otomatik)")
    ap.add_argument("--cam-height", type=float, default=None, help="kamera yüksekliğini elle ver (m)")
    ap.add_argument("--lane-width", type=float, default=3.6, help="KITTI 500 karede LiDAR ~3,63 m gösterdi")
    ap.add_argument("--car-width", type=float, default=1.8,
                    help="binek araç genişliği önseli (m): Avrupa ~1,8; ABD (AV2) 500 karede LiDAR ~2,04 m gösterdi")
    ap.add_argument("--lane-sigma", type=float, default=0.25)
    ap.add_argument("--vis", type=int, default=0, help="ilk N kare için kontrol görseli kaydet")
    ap.add_argument("--out", default="results")
    ap.add_argument("--error-model", default=None, help="öğrenilmiş hata modeli JSON (ogrenilmis yöntemi)")
    ap.add_argument("--exclude", nargs="*", default=[], help="bu frames.csv dosyalarındaki kareleri atla")
    ap.add_argument("--dump-all", action="store_true", help="dökümde tüm LiDAR noktalarını sakla (örtme analizi için)")
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("UYARI: GPU görülmedi, CPU'da yavaş çalışacak. "
              "RTX 50 serisi için torch'u cu128 derlemesiyle kur (README'deki komut).")
    else:
        print("GPU:", torch.cuda.get_device_name(0))

    cfg = DS_CFG[args.dataset]
    WIDTH_PRIOR["car"] = (args.car_width, WIDTH_PRIOR["car"][1])
    exclude = []
    for ex in args.exclude:
        import pandas as pd
        for k in pd.read_csv(ex)["kare"]:
            exclude.append((Path(k).parent.name, Path(k).stem))
    if exclude:
        print(f"{len(exclude)} kare dışarıda bırakılıyor (--exclude)")
    args.error_model = json.loads(Path(args.error_model).read_text(encoding="utf-8")) if args.error_model else None
    files = list_frames(args.root, args.dataset, args.n, args.seed, exclude)
    out = Path(args.out) / f"stage1_{args.dataset}_{time.strftime('%Y%m%d_%H%M%S')}"
    (out / "vis").mkdir(parents=True, exist_ok=True)
    (out / "dump").mkdir(parents=True, exist_ok=True)
    models = Models(args.det, args.depth, device)
    rng = np.random.default_rng(args.seed)
    stats, stats_road = BandStats(), BandStats()
    anchor_rows, frame_rows = [], []
    args.vis_left = args.vis
    t0 = time.time()
    for i, f in enumerate(files):
        try:
            fr = load_frame(f)
        except Exception as e:
            print("atlandı:", f, e)
            continue
        if args.cam_height:
            h = args.cam_height
        elif cfg["h"] is not None:
            h = cfg["h"]
        else:
            h = av2_cam_height(Path(f).parent, rng)
        r = process_frame(fr, models, h, cfg["hood"], args, rng)
        for m, (zp, inv) in r["preds"].items():
            stats.add(m, zp, r["lz"], inv)
            rd = r["road"]
            stats_road.add(m, zp[rd], r["lz"][rd], inv[rd])
        cnt = {k: sum(a["kind"] == k for a in r["anchors"]) for k in "ABC"}
        s, t = r["fits"].get("olcek_kaydirma", (np.nan, np.nan))
        row = dict(kare=f, h=h, ufuk=r["v_h"], ufuk_kaynak=r["src"], tespit=r["n_det"],
                   A=cnt["A"], B=cnt["B"], C=cnt["C"], s=s, t=t, cap_aralik=r["meta"]["span"],
                   kalibre=int("olcek_kaydirma" in r["fits"]), lidar_max=float(r["lz"].max()))
        for m, (zp, inv) in r["preds"].items():       # kare başına hata: hangi kareler kötü?
            rel = np.abs(zp / r["lz"] - 1)
            row[f"absrel_{m}"] = float(rel.mean())
            row[f"absrel40_{m}"] = float(rel[r["lz"] >= 40].mean()) if (r["lz"] >= 40).any() else np.nan
        frame_rows.append(row)
        np.savez_compressed(out / "dump" / f"{i:04d}_{Path(f).parent.name}_{Path(f).stem}.npz", **r["dump"])
        for a in r["anchors"]:
            anchor_rows.append(dict(kare=Path(f).stem, tur=a["kind"], nesne=a["obj"], Z=a["Z"], sigma=a["sigma"],
                                    lidar=a["lidar"], n_lidar=a["n_lidar"], hata_yuzde=a["err_pct"],
                                    huber_w=a.get("huber_w", np.nan), u=a["u"], v=a["v"]))
        if args.vis_left > 0:
            draw_vis(fr["img"], r["anchors"], r["lanes"], r["v_h"], r["Zmap"], out / "vis" / f"{i:04d}_{Path(f).stem}.jpg")
            args.vis_left -= 1
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"{i + 1}/{len(files)} kare | {el / (i + 1):.2f} s/kare | kalan ~{el / (i + 1) * (len(files) - i - 1) / 60:.1f} dk")

    import pandas as pd
    bands = pd.DataFrame(stats.table())
    bands_road = pd.DataFrame(stats_road.table())
    bands_road.to_csv(out / "bands_yol.csv", index=False)
    anchors = pd.DataFrame(anchor_rows)
    frames = pd.DataFrame(frame_rows)
    bands.to_csv(out / "bands.csv", index=False)
    anchors.to_csv(out / "anchors.csv", index=False)
    frames.to_csv(out / "frames.csv", index=False)

    lines = [f"SelfAnchor Aşama 1 — {args.dataset}, {len(frames)} kare, model {args.depth}",
             f"Kalibre edilebilen kare: {frames.kalibre.sum()} / {len(frames)}  "
             f"(çapasız kareler 'olcek_kaydirma' satırına girmez)",
             f"Ufuk kaynağı: {frames.ufuk_kaynak.value_counts().to_dict()}",
             f"Kare başına ortalama çapa: A {frames.A.mean():.1f}  B {frames.B.mean():.1f}  C {frames.C.mean():.1f}",
             "", "AbsRel (düşük = iyi) — satır: yöntem, sütun: LiDAR mesafe bandı (m)"]
    piv = bands.pivot(index="yontem", columns="bant", values="absrel").reindex(METHODS)
    piv = piv[[f"{a}-{b}" for a, b in BANDS]]
    lines.append(piv.round(3).to_string())
    lines += ["", "Nokta sayısı (bant başına):",
              bands[bands.yontem == "lidar_ust_sinir"].set_index("bant")["n"].reindex(piv.columns).to_string()]
    pr = bands_road.pivot(index="yontem", columns="bant", values="absrel").reindex(METHODS)[piv.columns]
    lines += ["", "YOL + NESNE BÖLGESİ (ufkun altı; ağaç/tel/direk noktaları hariç) — AbsRel:", pr.round(3).to_string(),
              "δ<1.25 (yüksek = iyi):",
              bands_road.pivot(index="yontem", columns="bant", values="delta1").reindex(METHODS)[piv.columns].round(3).to_string()]
    lines += ["", "Aykırı nokta oranı (|tahmin/LiDAR − 1| > 0,5) — AbsRel'i kuyruk mu sürüklüyor?"]
    lines.append(bands.pivot(index="yontem", columns="bant", values="aykiri").reindex(METHODS)[piv.columns].round(3).to_string())
    lines += ["", "Geometrik ortalama oran tahmin/LiDAR (1 = yanlılık yok):"]
    lines.append(bands.pivot(index="yontem", columns="bant", values="geo_oran").reindex(METHODS)[piv.columns].round(3).to_string())
    if len(anchors):
        an = anchors.dropna(subset=["hata_yuzde"]).copy()
        an["mesafe"] = pd.cut(an.lidar, [0, 20, 40, 60, 80, 120, 250])
        lines += ["", "Çapa hatası: medyan |hata| % (LiDAR referanslı)"]
        lines.append(an.assign(abs_hata=an.hata_yuzde.abs())
                     .pivot_table(index="tur", columns="mesafe", values="abs_hata", aggfunc="median", observed=False)
                     .round(1).to_string())
        lines += ["", "Çapa sayısı"]
        lines.append(an.pivot_table(index="tur", columns="mesafe", values="Z", aggfunc="count", observed=False).to_string())
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt + f"\n\nSonuçlar: {out.resolve()}")


if __name__ == "__main__":
    main()
