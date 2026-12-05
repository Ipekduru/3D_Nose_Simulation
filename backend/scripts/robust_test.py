"""A'nın sağlamlık testi: aynı fotoğraf setinden zorlu varyantlar üretip A adımlarını çalıştırır.

Kullanım (backend/ içinden):
    py -3.11 -m scripts.robust_test ..\\data\\test\\2.jpeg ..\\data\\test\\1.jpeg ..\\data\\test\\3.jpeg [profil.jpeg]
Sıra: ön, sağ çapraz, sol çapraz, (isteğe bağlı: arka planı karışık bir fotoğraf → arka plan testi için)
Çıktı: outputs/robust_test/<durum>/ (girdiler + head.obj) ve outputs/robust_test/ozet.jpg (burun profilleri)
Her durum için: bulunan görünümler, açılar, oturtma hatası, burun freni, süreler, hata varsa mesajı.
"""
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

from app import config
from core import face_contour, fit, landmarks, nose_contour, regions
from core.flame.model import Flame

OUT = config.OUTPUTS / "robust_test"
BRAKE = {0: "-", 1: "sayısal", 2: "aşırı oynama", 3: "kazanç yok"}   # yüz adımında 2 = landmark hatası arttı


def _read(p):
    rgb, _ = landmarks.load_rgb(Path(p))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _clutter(img, bg):
    """Beyaz duvarı (parlak, renksiz pikseller) karışık bir arka planla değiştirir."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    wall = ((hsv[..., 2] > 150) & (hsv[..., 1] < 45)).astype(np.uint8)
    wall = cv2.morphologyEx(wall, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    bgr = cv2.resize(bg, (img.shape[1], img.shape[0]))
    m = cv2.GaussianBlur(wall.astype(np.float32), (0, 0), 1.5)[..., None]
    return (img * (1 - m) + bgr * m).astype(np.uint8)


def cases(front, right, left, bg=None):
    F, R, L = _read(front), _read(right), _read(left)
    down = lambda im, s: cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)  # noqa: E731
    jpeg = lambda im, q: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)  # noqa: E731
    dark = lambda im: np.clip(im.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)  # noqa: E731
    c = {
        "normal": {"front": F, "right45": R, "left45": L},
        "ayni_capraz_iki_kez": {"front": F, "right45": L, "left45": L},
        "etiketler_ters": {"front": F, "right45": L, "left45": R},
        "tek_capraz": {"front": F, "right45": L},
        "yalniz_on": {"front": F},
        "dusuk_cozunurluk_%35": {k: down(v, 0.35) for k, v in {"front": F, "right45": R, "left45": L}.items()},
        "agir_jpeg_q12": {k: jpeg(v, 12) for k, v in {"front": F, "right45": R, "left45": L}.items()},
        "karanlik": {k: dark(v) for k, v in {"front": F, "right45": R, "left45": L}.items()},
        "ayna": {"front": cv2.flip(F, 1), "right45": cv2.flip(L, 1), "left45": cv2.flip(R, 1)},
        "yan_yatmis_on": {"front": cv2.rotate(F, cv2.ROTATE_90_CLOCKWISE), "right45": R, "left45": L},
    }
    if bg is not None:
        B = _read(bg)
        c["karisik_arka_plan"] = {k: _clutter(v, B) for k, v in {"front": F, "right45": R, "left45": L}.items()}
    return c


def _nose_profile(v, faces, S=220):
    tip = v[np.argmax(v[:, 2])]
    p = v - tip + np.array([0, 0, 0.04])
    img = np.full((S, S, 3), 255, np.uint8)
    tri = p[faces][:, :, [2, 1, 0]] * np.array([1, 1, -1])     # yandan (+Z sağa)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    sc = S / 0.11
    for i in np.argsort(tri[:, :, 2].mean(1)):
        if n[i, 2] <= 0:
            continue
        pts = np.stack([S / 2 + tri[i, :, 0] * sc, S / 2 - tri[i, :, 1] * sc], 1)
        g = int(70 + 180 * max(0.0, n[i] @ np.array([0.3, 0.4, 0.86])))
        cv2.fillConvexPoly(img, np.round(pts * 4).astype(np.int32), (g, g, g), shift=2)
    return img


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    flame = Flame(config.FLAME_NPZ, device=config.DEVICE)
    lmk = landmarks.create_landmarker()
    rows, tiles = [], []
    for name, imgs in cases(*args[:3], bg=args[3] if len(args) > 3 else None).items():
        d = OUT / name
        d.mkdir(exist_ok=True)
        inputs = {}
        for k, im in imgs.items():
            inputs[k] = d / f"{k}.jpg"
            cv2.imwrite(str(inputs[k]), im)
        row = {"durum": name}
        t0 = time.perf_counter()
        try:
            lms = landmarks.detect_all(inputs, lmk)
            found = [k for k in inputs if f"{k}_pts" in lms]
            row["görünüm"] = f"{len(found)}/{len(inputs)}"
            row["yaw"] = " ".join(f"{float(lms[f'{k}_yaw']):+.0f}" for k in found)
            t1 = time.perf_counter()
            res = fit.fit_multiview(lms, flame)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            row["fit_px"] = " ".join(f"{float(res[f'err_{k}']):.1f}" for k in found)
            fr = face_contour.refine(res, lms, inputs, flame)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t25 = time.perf_counter()
            fb = [float(fr[k]) for k in fr if k.startswith("face_sil_before_")]
            fa = [float(fr[k]) for k in fr if k.startswith("face_sil_after_")]
            row["yüz_fren"] = BRAKE[int(fr["face_brake"])] if "face_brake" in fr else "-"
            row["yüz_px"] = f"{np.mean(fb):.0f}→{np.mean(fa):.0f}" if fb and fa else "-"
            row["boyun_°"] = f"{float(fr.get('neck_deg', 0)):+.0f}"
            nr = nose_contour.refine(fr["verts"], res, lms, inputs, faces=flame.faces, device=config.DEVICE)
            t3 = time.perf_counter()
            reg = regions.build(nr["verts"])
            row["fren"] = BRAKE[int(nr.get("nose_brake", 0))] if "nose_brake" in nr else "atlandı (çapraz yok)"
            sb = [float(nr[k]) for k in nr if k.startswith("sil_before_")]
            sa = [float(nr[k]) for k in nr if k.startswith("sil_after_")]
            row["uç_mm"] = f"{float(nr['nose_tip_mm']):.1f}" if "nose_tip_mm" in nr else "-"
            row["siluet_px"] = f"{np.mean(sb):.0f}→{np.mean(sa):.0f}" if sb and sa else "-"
            row["süre_s"] = f"{t1 - t0:.1f}+{t2 - t1:.1f}+{t25 - t2:.1f}+{t3 - t25:.1f}"
            row["sonuç"] = "OK" if reg["anchors"] else "bölge yok"
            with open(d / "head.obj", "w") as fh:
                fh.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in nr["verts"])
                fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in flame.faces)
            tile = _nose_profile(nr["verts"], flame.faces)
        except Exception as e:  # noqa: BLE001
            row["sonuç"] = f"HATA: {type(e).__name__}: {e}"
            traceback.print_exc(limit=2)
            tile = np.full((220, 220, 3), 230, np.uint8)
        cv2.putText(tile, name[:24], (4, 14), 0, 0.4, (0, 0, 200), 1)
        tiles.append(tile)
        rows.append(row)
        print(" | ".join(f"{k}: {v}" for k, v in row.items()), flush=True)

    while len(tiles) % 4:
        tiles.append(np.full((220, 220, 3), 255, np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(OUT / "ozet.jpg"), grid)
    print("çıktı:", OUT)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit("Kullanım: py -3.11 -m scripts.robust_test <ön> <sağ45> <sol45> [karışık_arka_plan_foto]")
    main(sys.argv[1:])
