"""İlk kafa testi: fotoğraflar → MediaPipe → FLAME oturtma → OBJ + üst üste çizim.

Kullanım (backend/ içinden):
    py -3.11 -m scripts.fit_test front=..\\data\\test\\2.jpeg right45=..\\data\\test\\1.jpeg left45=..\\data\\test\\3.jpeg
Çıktı: outputs/fit_test/head.obj ve <ad>_overlay.jpg
  yeşil = MediaPipe noktası, kırmızı = oturtulmuş FLAME landmark'ı, mavi = FLAME yüzeyi (seyrek)
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from app import config
from core import face_contour, fit, landmarks, nose_contour
from core.flame.model import Flame
from core.flame import embedding

OUT = config.OUTPUTS / "fit_test"


def write_obj(path, v, f):
    with open(path, "w") as fh:
        fh.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in v)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)


def main(args):
    inputs = {a.split("=", 1)[0]: Path(a.split("=", 1)[1]) for a in args}
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    flame = Flame(config.FLAME_NPZ, device=config.DEVICE)
    lmk = landmarks.create_landmarker()
    t1 = time.perf_counter()
    lms = landmarks.detect_all(inputs, lmk)
    t2 = time.perf_counter()
    res = fit.fit_multiview(lms, flame)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t3 = time.perf_counter()
    print(f"yükleme {t1 - t0:.1f}s | landmark {t2 - t1:.1f}s | oturtma {t3 - t2:.1f}s | cihaz {flame.device}")

    missing = [n for n in inputs if f"{n}_pts" not in lms]
    if missing:
        print("yüz bulunamadı:", missing)

    v = res["verts"]
    size = v.max(0) - v.min(0)
    print(f"kafa boyutu (x,y,z) mm: {np.round(size * 1000).astype(int)}")
    b = res["betas"]
    print(f"betas |max| {np.abs(b).max():.2f}  ilk 5: {np.round(b[:5], 2)}  expr |max| {np.abs(res['expr']).max():.2f}")
    write_obj(OUT / "head.obj", v, flame.faces)

    emb = embedding.load(config.MP_EMBEDDING, flame.faces)
    l3 = embedding.landmarks_3d(v, emb)
    for ad in [n for n in inputs if f"{n}_pts" in lms]:
        Rt, f = res[f"cam_{ad}"], float(res[f"f_{ad}"])
        h, w = lms[f"{ad}_hw"]
        yaw_fit = np.degrees(np.arctan2(Rt[0, 2], Rt[2, 2]))
        print(f"  {ad:<8} MediaPipe yaw {float(lms[f'{ad}_yaw']):+6.1f}°  oturtma yaw {yaw_fit:+6.1f}°  "
              f"uzaklık {-Rt[2, 3] * 100:5.1f} cm  ort. hata {float(res[f'err_{ad}']):.1f} px")

        def proj(p):
            pc = p @ Rt[:, :3].T + Rt[:, 3]
            return np.stack([w / 2 + f * pc[:, 0] / -pc[:, 2], h / 2 - f * pc[:, 1] / -pc[:, 2]], -1)

        rgb, _ = landmarks.load_rgb(inputs[ad])
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        r = max(2, int(w) // 500)
        for x, y in proj(v[::4]):
            cv2.circle(img, (int(x), int(y)), 1, (255, 120, 0), -1)
        for x, y in lms[f"{ad}_pts"][emb.mp_idx]:
            cv2.circle(img, (int(x), int(y)), r, (0, 255, 0), -1)
        for x, y in proj(l3):
            cv2.circle(img, (int(x), int(y)), r, (0, 0, 255), -1)
        cv2.imwrite(str(OUT / f"{ad}_overlay.jpg"), img)
    # Yüz çevresi (çene/yanak hattı)
    t35 = time.perf_counter()
    fr = face_contour.refine(res, lms, inputs, flame)
    print(f"\nyüz: {time.perf_counter() - t35:.1f}s | fren {int(fr.get('face_brake', -1))} | landmark "
          f"{float(fr.get('face_lmk_before', np.nan)):.1f} → {float(fr.get('face_lmk_after', np.nan)):.1f} px | boyun açısı "
          f"{float(fr.get('neck_deg', 0)):+.1f}° " + " ".join(f"{k[9:]}:{float(x):+.1f}" for k, x in fr.items() if k.startswith('neck_deg_')))
    for ad in inputs:
        if f"face_sil_before_{ad}" in fr:
            print(f"  {ad:<8} yüz çevresi kenara uzaklık {float(fr[f'face_sil_before_{ad}']):.1f} px → "
                  f"{float(fr.get(f'face_sil_after_{ad}', np.nan)):.1f} px")
    write_obj(OUT / "head_face.obj", fr["verts"], flame.faces)

    # Burun iyileştirme
    t4 = time.perf_counter()
    nr = nose_contour.refine(fr["verts"], res, lms, inputs, faces=flame.faces, device=config.DEVICE)
    print(f"\nburun: {time.perf_counter() - t4:.1f}s | bölge {len(nr['nose_region'])} köşe | "
          f"en çok {float(nr['nose_max_mm']):.1f} mm, ort. {float(nr['nose_mean_mm']):.1f} mm oynadı")
    write_obj(OUT / "head_nose.obj", nr["verts"], flame.faces)
    for ad in inputs:
        if f"sil_before_{ad}" in nr:
            print(f"  {ad:<8} burun silueti kenara uzaklık {float(nr[f'sil_before_{ad}']):.1f} px → "
                  f"{float(nr.get(f'sil_after_{ad}', np.nan)):.1f} px")

    # Bölgeler + dokusuz GLB (C arayüzde araçları gerçek kafayla deneyebilsin).
    # UV yok → GLB köşe sırası = FLAME sırası, regions.json indeksleri birebir geçerli.
    import trimesh
    from core import export, regions
    t5 = time.perf_counter()
    reg = regions.build(nr["verts"])
    print(f"bölgeler: {time.perf_counter() - t5:.1f}s | " +
          " ".join(f"{k}:{len(i)}" for k, (i, _) in reg["regions"].items()))
    trimesh.Trimesh(nr["verts"], flame.faces, process=False).export(OUT / "model.glb", file_type="glb")
    export._write_regions(OUT, reg, np.arange(len(nr["verts"])), len(nr["verts"]))
    print("çıktı:", OUT)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Kullanım: py -3.11 -m scripts.fit_test front=<foto> right45=<foto> left45=<foto>")
    main(sys.argv[1:])
