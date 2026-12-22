#!/usr/bin/env python3
"""
SelfAnchor veri indirici — 200 GB disk için "indir -> işle -> sil".

Her veri setinden yalnız projenin kullandığı kısmı indirir, ortak bir formata
çevirir ve ham dosyaları siler. Çıktı biçimi (her kare için bir .npz):
    u, v : uint16  LiDAR noktasının görüntüdeki pikseli
    z    : float16 kamera ekseni boyunca derinlik (m)
    K    : float32 3x3 kamera matrisi (kaydedilen görüntünün çözünürlüğünde)
    hw   : int32   [yükseklik, genişlik]
    img  : görüntü dosyasının .npz'ye göre yolu

KURULUM
    pip install requests numpy pillow pandas pyarrow tqdm
    AV2 için:        pip install s5cmd
    ZOD için:        pip install "zod[cli]"
    KITScenes/Truck: pip install huggingface_hub  ->  hf auth login
                     (önce HF sayfasında veri seti koşullarını kendin kabul et)

KULLANIM
    python scripts/selfanchor_data.py --root data kitti vkitti
    python scripts/selfanchor_data.py --root data av2 --av2-logs 300
    python scripts/selfanchor_data.py --root data zod --zod-url "<mailde gelen link>"
    python scripts/selfanchor_data.py --root data kitscenes truckdrive
    python scripts/selfanchor_data.py --root data manual     # elle indirilecekler
    python scripts/selfanchor_data.py --root data all --zod-url "..."

Yarıda kesilirse aynı komutu tekrar çalıştır: biten adımları atlar,
yarım kalan indirmeleri kaldığı yerden sürdürür.

LİSANS: Bu script hiçbir lisansı senin yerine kabul etmez. KITTI'ye kayıt olmak,
Virtual KITTI 2, ZOD, KITScenes ve TruckDrive koşullarını okuyup kabul etmek
sana kalıyor. Setlerin çoğu yalnız ticari olmayan kullanım içindir.
"""
import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # tqdm yoksa ilerleme çubuğu olmadan çalışır
    tqdm = None

GB = 1024 ** 3


# --------------------------------------------------------------------------- #
# Genel yardımcılar
# --------------------------------------------------------------------------- #
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_gb(path):
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / GB


def dir_gb(path):
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / GB


class Budget:
    """Klasör boyutu --cap-gb'yi, diskteki boş yer --reserve-gb'nin altını geçmesin."""

    def __init__(self, root, cap_gb, reserve_gb):
        self.root, self.cap, self.reserve = root, cap_gb, reserve_gb

    def need(self, gb, what):
        free, used = free_gb(self.root), dir_gb(self.root)
        log(f"{what}: ~{gb:.0f} GB gerekiyor | klasör {used:.1f} GB | diskte boş {free:.1f} GB")
        if free - gb < self.reserve:
            raise SystemExit(f"Yetersiz disk: {what} için {gb:.0f} GB + {self.reserve:.0f} GB pay lazım, "
                             f"boş yer {free:.1f} GB.")
        if used + gb > self.cap:
            raise SystemExit(f"{self.cap:.0f} GB bütçe aşılacak ({what}). Gerekirse --cap-gb ile değiştir.")


def download(url, dest, retries=6):
    """Kaldığı yerden sürdürülebilen HTTP indirme. Bitince yanına .done koyar."""
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = dest.with_name(dest.name + ".done")
    if done.exists() and dest.exists():
        log(f"zaten var: {dest.name}")
        return dest
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        pos = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:  # dosya zaten tamamen inmiş
                    break
                r.raise_for_status()
                if pos and r.status_code != 206:  # sunucu Range'i desteklemedi
                    pos = 0
                total = int(r.headers.get("Content-Length", 0)) + pos
                bar = tqdm(total=total, initial=pos, unit="B", unit_scale=True,
                           desc=dest.name) if tqdm else None
                with open(part, "ab" if pos else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        if bar:
                            bar.update(len(chunk))
                if bar:
                    bar.close()
            break
        except Exception as e:  # ağ kopması vb.
            log(f"indirme hatası ({attempt}/{retries}): {e} — tekrar denenecek")
            time.sleep(5 * attempt)
    else:
        raise RuntimeError(f"indirilemedi: {url}")
    part.replace(dest)
    done.touch()
    return dest


def safe_rel(name):
    p = Path(name)
    return None if p.is_absolute() or ".." in p.parts else p


def stream_tar(url, out_dir, keep, gz=False):
    """Tar'ı diske kaydetmeden akıtarak açar; yalnız keep(name) True olanları yazar."""
    import requests

    n = 0
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        with tarfile.open(fileobj=r.raw, mode="r|gz" if gz else "r|") as tf:
            for m in tf:
                if not m.isfile() or not keep(m.name):
                    continue
                rel = safe_rel(m.name)
                if rel is None:
                    continue
                dst = Path(out_dir) / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
                n += 1
                if n % 2000 == 0:
                    log(f"  {n} dosya açıldı")
    return n


def extract_zip(zpath, out_dir, keep):
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if info.is_dir() or not keep(info.filename):
                continue
            rel = safe_rel(info.filename)
            if rel is None:
                continue
            dst = Path(out_dir) / rel
            if dst.exists() and dst.stat().st_size == info.file_size:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(dst, "wb") as f:
                shutil.copyfileobj(src, f)
            n += 1
    return n


def pack_points(u, v, z, W, H, zmin=0.5, zmax=1000.0):
    """Görüntü içine düşen noktaları tutar; aynı piksele düşenlerden en yakını kalır."""
    m = (z > zmin) & (z < zmax) & np.isfinite(u) & np.isfinite(v)
    u, v, z = u[m], v[m], z[m]
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    m = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui, vi, z = ui[m], vi[m], z[m]
    order = np.argsort(z)
    ui, vi, z = ui[order], vi[order], z[order]
    _, keep = np.unique(vi * W + ui, return_index=True)
    return ui[keep].astype(np.uint16), vi[keep].astype(np.uint16), z[keep].astype(np.float16)


def save_frame(path, u, v, z, K, W, H, img_rel, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, u=u, v=v, z=z, K=np.asarray(K, np.float32),
                        hw=np.array([H, W], np.int32), img=np.array(str(img_rel)), **extra)


def quat_to_R(qw, qx, qy, qz):
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


# --------------------------------------------------------------------------- #
# 1) KITTI 3D Object
# --------------------------------------------------------------------------- #
KITTI_BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
KITTI_RE = re.compile(r"(training|testing)/(velodyne|calib|image_2|label_2)/(\d{6})\.(bin|txt|png)$")


def parse_kitti_calib(text):
    d = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            if v.split():
                d[k.strip()] = np.array(v.split(), dtype=np.float64)
    P2 = d["P2"].reshape(3, 4)
    R0 = np.eye(4)
    R0[:3, :3] = d["R0_rect"].reshape(3, 3)
    Tr = np.eye(4)
    Tr[:3, :] = d["Tr_velo_to_cam"].reshape(3, 4)
    return P2, R0, Tr


def kitti_project(bin_bytes, calib, W, H):
    P2, R0, Tr = calib
    pts = np.frombuffer(bin_bytes, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    X = np.c_[pts, np.ones(len(pts))]
    cam = R0 @ Tr @ X.T                       # 4xN, düzeltilmiş kamera 0 çerçevesi
    uvw = P2 @ cam                            # 3xN, kamera 2 görüntü düzlemi
    z = cam[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
    return pack_points(u, v, z, W, H)


def step_kitti(root, budget, args):
    from PIL import Image

    d = root / "kitti"
    if (d / ".done").exists():
        log("KITTI zaten hazır")
        return
    raw = d / "_indir"
    log("KITTI: kalibrasyon ve etiketler")
    cz = download(KITTI_BASE + "data_object_calib.zip", raw / "data_object_calib.zip")
    lz = download(KITTI_BASE + "data_object_label_2.zip", raw / "data_object_label_2.zip")
    extract_zip(lz, d, lambda n: "/label_2/" in n)
    calibs = {}
    with zipfile.ZipFile(cz) as z:
        for n in z.namelist():
            m = KITTI_RE.search(n)
            if m and m.group(2) == "calib":
                calibs[(m.group(1), m.group(3))] = parse_kitti_calib(z.read(n).decode())
    extract_zip(cz, d, lambda n: "/calib/" in n)

    if not (d / ".images_done").exists():
        budget.need(26, "KITTI görüntüleri (zip + açılmış hâli)")
        iz = download(KITTI_BASE + "data_object_image_2.zip", raw / "data_object_image_2.zip")
        log("KITTI: görüntüler açılıyor")
        extract_zip(iz, d, lambda n: "/image_2/" in n)
        iz.unlink()
        (d / ".images_done").touch()

    budget.need(32, "KITTI LiDAR (zip + nokta listeleri)")
    vz = download(KITTI_BASE + "data_object_velodyne.zip", raw / "data_object_velodyne.zip")
    log("KITTI: LiDAR taramaları görüntüye izdüşürülüyor (zip açılmadan)")
    with zipfile.ZipFile(vz) as z:
        names = [n for n in z.namelist() if (m := KITTI_RE.search(n)) and m.group(2) == "velodyne"]
        for n in (tqdm(names, desc="KITTI LiDAR->npz") if tqdm else names):
            split, idx = KITTI_RE.search(n).group(1, 3)
            out = d / "points" / split / f"{idx}.npz"
            if out.exists():
                continue
            img = d / split / "image_2" / f"{idx}.png"
            if (split, idx) not in calibs or not img.exists():
                continue
            with Image.open(img) as im:
                W, H = im.size
            u, v, zz = kitti_project(z.read(n), calibs[(split, idx)], W, H)
            P2 = calibs[(split, idx)][0]
            save_frame(out, u, v, zz, P2[:, :3], W, H,
                       Path("..") / ".." / split / "image_2" / f"{idx}.png", P=P2.astype(np.float32))
    vz.unlink()
    for f in raw.glob("*"):
        if f.suffix in (".zip", ".done") and "calib" not in f.name:
            f.unlink()
    (d / ".done").touch()
    log(f"KITTI tamam: {dir_gb(d):.1f} GB")


# --------------------------------------------------------------------------- #
# 2) Virtual KITTI 2 — yalnız RGB + derinlik, yalnız sol kamera (Camera_0)
# --------------------------------------------------------------------------- #
VK_BASE = "https://download.europe.naverlabs.com//virtual_kitti_2.0.3/"
VK_PAGE = "https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2"


def step_vkitti(root, budget, args):
    d = root / "vkitti2"
    files = [("vkitti_2.0.3_textgt.tar.gz", True, 1),
             ("vkitti_2.0.3_rgb.tar", False, 5),
             ("vkitti_2.0.3_depth.tar", False, 5)]
    for name, gz, need in files:
        mk = d / f".{name}.done"
        if mk.exists():
            log(f"zaten var: {name}")
            continue
        budget.need(need, name)
        keep = (lambda n: True) if gz else (lambda n: "/Camera_0/" in n)
        try:
            n = stream_tar(VK_BASE + name, d, keep, gz)
        except Exception as e:
            log(f"{name} indirilemedi ({e}). Dosyayı şu sayfadan elle indir: {VK_PAGE}")
            continue
        mk.touch()
        log(f"{name}: {n} dosya")
    log(f"Virtual KITTI 2: {dir_gb(d):.1f} GB  (derinlik PNG'leri uint16, santimetre)")


# --------------------------------------------------------------------------- #
# 3) Argoverse 2 Sensor — yalnız ön kamera + LiDAR, seyreltilmiş
# --------------------------------------------------------------------------- #
AV2_BUCKET = "s3://argoverse/datasets/av2/sensor"
AV2_CAM = "ring_front_center"


def s5(*args, capture=False):
    exe = shutil.which("s5cmd")
    if not exe:
        raise SystemExit("s5cmd bulunamadı. Kur: pip install s5cmd")
    cmd = [exe, "--no-sign-request", *map(str, args)]
    if capture:
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def s5_ls_names(prefix):
    """s5cmd ls çıktısındaki son sütun (dosya ya da 'klasör/' adı)."""
    out = s5("ls", prefix, capture=True)
    return [ln.split()[-1] for ln in out.splitlines() if ln.strip()]


def pick(row, *names):
    for n in names:
        if n in row.index:
            return row[n]
    raise KeyError(f"sütun bulunamadı: {names}; mevcut: {list(row.index)}")


def av2_process_log(tmp, out, scale):
    import pandas as pd
    from PIL import Image

    ext = pd.read_feather(tmp / "calibration" / "egovehicle_SE3_sensor.feather")
    intr = pd.read_feather(tmp / "calibration" / "intrinsics.feather")
    e = ext[ext["sensor_name"] == AV2_CAM].iloc[0]
    k = intr[intr["sensor_name"] == AV2_CAM].iloc[0]
    R_ec = quat_to_R(e["qw"], e["qx"], e["qy"], e["qz"])      # kamera -> araç
    t_ec = np.array([e["tx_m"], e["ty_m"], e["tz_m"]])
    fx, fy = pick(k, "fx_px", "fx"), pick(k, "fy_px", "fy")
    cx, cy = pick(k, "cx_px", "cx"), pick(k, "cy_px", "cy")
    k1, k2, k3 = (float(pick(k, c)) for c in ("k1", "k2", "k3"))
    W0, H0 = int(pick(k, "width_px", "width")), int(pick(k, "height_px", "height"))
    W, H = round(W0 * scale), round(H0 * scale)
    Ks = np.array([[fx * scale, 0, (cx + 0.5) * scale - 0.5],
                   [0, fy * scale, (cy + 0.5) * scale - 0.5], [0, 0, 1.0]])

    poses = pd.read_feather(tmp / "city_SE3_egovehicle.feather")
    pts_ts = poses["timestamp_ns"].to_numpy()

    def pose(ts):
        p = poses.iloc[int(np.argmin(np.abs(pts_ts - ts)))]
        return quat_to_R(p["qw"], p["qx"], p["qy"], p["qz"]), np.array([p["tx_m"], p["ty_m"], p["tz_m"]])

    cams = {int(p.stem): p for p in (tmp / "cam").glob("*.jpg")}
    cam_ts = np.array(sorted(cams))
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for lp in sorted((tmp / "lidar").glob("*.feather")):
        tl = int(lp.stem)
        tc = int(cam_ts[np.argmin(np.abs(cam_ts - tl))])
        if abs(tc - tl) > 60_000_000:          # 60 ms'den uzak eşleşme yok
            continue
        P = pd.read_feather(lp, columns=["x", "y", "z"]).to_numpy(np.float64)  # araç çerçevesi (t_lidar)
        Rl, tl_ = pose(tl)
        Rc, tc_ = pose(tc)
        P = ((P @ Rl.T + tl_) - tc_) @ Rc      # araç hareketini telafi et: t_lidar -> t_kamera
        Pc = (P - t_ec) @ R_ec                 # araç -> kamera (OpenCV: x sağ, y aşağı, z ileri)
        z = Pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = Pc[:, 0] / z, Pc[:, 1] / z
        ok = (z > 0.5) & (np.abs(x) < 2) & (np.abs(y) < 2)
        x, y, z = x[ok], y[ok], z[ok]
        r2 = x * x + y * y
        f = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3   # görüntüler ham (bozulmalı) olduğu için
        u = ((fx * x * f + cx) + 0.5) * scale - 0.5
        v = ((fy * y * f + cy) + 0.5) * scale - 0.5
        uu, vv, zz = pack_points(u, v, z, W, H)
        with Image.open(cams[tc]) as im:
            im.convert("RGB").resize((W, H), Image.BILINEAR).save(out / f"{tc}.jpg", quality=90)
        save_frame(out / f"{tc}.npz", uu, vv, zz, Ks, W, H, f"{tc}.jpg")
        n += 1
    meta = dict(camera=AV2_CAM, scale=scale, orig_hw=[H0, W0], K=Ks.tolist(),
                dist_k1k2k3=[k1, k2, k3], R_ego_cam=R_ec.tolist(), t_ego_cam=t_ec.tolist(),
                note="Görüntüler bozulma düzeltmesi yapılmadan küçültüldü; u,v bozulmalı görüntüye aittir.")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return n


def step_av2(root, budget, args):
    split = args.av2_split
    d = root / "av2" / split
    tmp = root / "_tmp_av2"
    log(f"AV2: {split} log listesi alınıyor")
    logs = [n.strip("/") for n in s5_ls_names(f"{AV2_BUCKET}/{split}/") if n.endswith("/")]
    random.Random(0).shuffle(logs)               # her seferinde aynı alt küme
    todo = logs[: args.av2_logs]
    log(f"AV2: {len(logs)} log içinden {len(todo)} tanesi işlenecek")
    for i, log_id in enumerate(todo):
        out = d / log_id
        if (out / ".done").exists():
            continue
        if i % 10 == 0:
            budget.need(2, f"AV2 log {i + 1}/{len(todo)}")
        shutil.rmtree(tmp, ignore_errors=True)
        B = f"{AV2_BUCKET}/{split}/{log_id}"
        # yalnız kullanılacak taramaları ve onlara en yakın kamera karelerini seç
        lid = sorted(int(n.split(".")[0]) for n in s5_ls_names(f"{B}/sensors/lidar/") if n.endswith(".feather"))
        lid = lid[:: args.av2_every]
        cam = np.array(sorted(int(n.split(".")[0]) for n in
                              s5_ls_names(f"{B}/sensors/cameras/{AV2_CAM}/") if n.endswith(".jpg")))
        want_cam = {int(cam[np.argmin(np.abs(cam - t))]) for t in lid}
        t = tmp.as_posix()
        cmds = [f'cp "{B}/calibration/*" "{t}/calibration/"',
                f'cp "{B}/city_SE3_egovehicle.feather" "{t}/"']
        cmds += [f'cp "{B}/sensors/lidar/{ts}.feather" "{t}/lidar/"' for ts in lid]
        cmds += [f'cp "{B}/sensors/cameras/{AV2_CAM}/{ts}.jpg" "{t}/cam/"' for ts in sorted(want_cam)]
        tmp.mkdir(parents=True, exist_ok=True)
        run_file = root / "_av2_cmds.txt"
        run_file.write_text("\n".join(cmds) + "\n")
        s5("run", run_file)
        n = av2_process_log(tmp, out, args.av2_scale)
        shutil.rmtree(tmp, ignore_errors=True)
        (out / ".done").touch()
        log(f"AV2 {i + 1}/{len(todo)} {log_id}: {n} kare")
    log(f"AV2 tamam: {dir_gb(root / 'av2'):.1f} GB")


# --------------------------------------------------------------------------- #
# 4) ZOD Frames mini
# --------------------------------------------------------------------------- #
def step_zod(root, budget, args):
    if not args.zod_url:
        log("ZOD atlandı: --zod-url verilmedi. Önce https://zod.zenseact.com adresinden başvur; "
            "onaylanınca mailde gelen linki --zod-url ile ver.")
        return
    exe = shutil.which("zod")
    if not exe:
        raise SystemExit('zod komutu bulunamadı. Kur: pip install "zod[cli]"')
    budget.need(15, "ZOD Frames mini")
    out = root / "zod"
    subprocess.run([exe, "download", "-y", f"--url={args.zod_url}", f"--output-dir={out}",
                    "--subset=frames", f"--version={args.zod_version}", "--dnat", "--no-blur"], check=True)
    log(f"ZOD tamam: {dir_gb(out):.1f} GB")


# --------------------------------------------------------------------------- #
# 5) Test setleri: KITScenes örneği ve TruckDrive sahneleri
# --------------------------------------------------------------------------- #
def step_kitscenes(root, budget, args):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("Kur: pip install huggingface_hub  ve sonra: hf auth login")
    budget.need(15, "KITScenes örnek sahne")
    out = root / "kitscenes_sample"
    try:
        snapshot_download(repo_id="KIT-MRT/KITScenes-Multimodal-Sample", repo_type="dataset", local_dir=out)
    except Exception as e:
        log(f"KITScenes indirilemedi: {e}\n  -> Hugging Face'te giriş yaptın mı (hf auth login) ve "
            "https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal-Sample sayfasında koşulları kabul ettin mi?")
        return
    log(f"KITScenes örnek: {dir_gb(out):.1f} GB")


def step_truckdrive(root, budget, args):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise SystemExit("Kur: pip install huggingface_hub  ve sonra: hf auth login")
    out = root / "truckdrive"
    try:
        script = hf_hub_download(repo_id="Torc-Robotics/TruckDrive", filename="download_truckdrive.py",
                                 repo_type="dataset", local_dir=out / "_script")
    except Exception as e:
        log(f"TruckDrive script'i alınamadı: {e}\n  -> https://huggingface.co/datasets/Torc-Robotics/TruckDrive "
            "sayfasında lisansı kabul et, hf auth login yap; script deponun başka bir klasöründeyse elle indir.")
        return
    for scene in args.truck_scenes:
        if (out / f".{scene}.done").exists():
            continue
        budget.need(8, f"TruckDrive {scene}")
        subprocess.run([sys.executable, script, "--out", str(out), "--scene", scene,
                        "--camera", "--lidar", "--calibration", "--accumulated-gt-depth",
                        "--unzip", "--remove-zips-after-unzip"], check=True)
        (out / f".{scene}.done").touch()
    log(f"TruckDrive: {dir_gb(out):.1f} GB")


# --------------------------------------------------------------------------- #
# 6) Elle indirilecekler
# --------------------------------------------------------------------------- #
def step_manual(root, budget, args):
    for name in ("tsttc", "2t2s"):
        (root / name).mkdir(parents=True, exist_ok=True)
    print(f"""
Elle indirmen gerekenler (script bunlara erişemez):

  TSTTC  -> https://github.com/tusen-ai/TSTTC  README'deki Baidu Cloud linki (şifre: rdh3).
            Yalnız 'val' klasörünü indir ve şuraya koy: {root / 'tsttc'}
  2T2S   -> https://light.princeton.edu/2t2s  sayfasındaki 'Dataset' -> hesap aç, erişim iste.
            İndirdiklerini şuraya koy: {root / '2t2s'}
""")


STEPS = {"kitti": step_kitti, "vkitti": step_vkitti, "av2": step_av2, "zod": step_zod,
         "kitscenes": step_kitscenes, "truckdrive": step_truckdrive, "manual": step_manual}


def main():
    ap = argparse.ArgumentParser(description="SelfAnchor veri indirici (200 GB planı)")
    ap.add_argument("steps", nargs="+", choices=list(STEPS) + ["all"])
    ap.add_argument("--root", required=True, help="verinin yazılacağı klasör, ör. D:/selfanchor_data")
    ap.add_argument("--cap-gb", type=float, default=190, help="klasörün en fazla büyüyebileceği boyut")
    ap.add_argument("--reserve-gb", type=float, default=5, help="diskte her zaman boş kalacak yer")
    ap.add_argument("--av2-split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--av2-logs", type=int, default=300, help="işlenecek AV2 log sayısı")
    ap.add_argument("--av2-every", type=int, default=2, help="her N LiDAR taramasından birini al (2 = 5 Hz)")
    ap.add_argument("--av2-scale", type=float, default=0.5, help="görüntü küçültme oranı")
    ap.add_argument("--zod-url", default="", help="ZOD başvurusu onaylanınca mailde gelen link")
    ap.add_argument("--zod-version", default="mini", choices=["mini", "full"])
    ap.add_argument("--truck-scenes", nargs="+", default=["scene_28_1"])
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    budget = Budget(root, args.cap_gb, args.reserve_gb)
    steps = list(STEPS) if "all" in args.steps else args.steps
    log(f"Hedef klasör: {root} | bütçe {args.cap_gb:.0f} GB | adımlar: {', '.join(steps)}")
    for s in steps:
        log(f"===== {s} =====")
        try:
            STEPS[s](root, budget, args)
        except SystemExit as e:
            log(f"{s} durdu: {e}")
        except Exception as e:
            log(f"{s} başarısız: {type(e).__name__}: {e} — sonraki adıma geçiliyor")
    log("Özet:")
    for sub in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        log(f"  {sub.name:20s} {dir_gb(sub):7.1f} GB")
    log(f"  {'TOPLAM':20s} {dir_gb(root):7.1f} GB")


if __name__ == "__main__":
    main()
