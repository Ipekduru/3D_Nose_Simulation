"""Fotoğraf açısı görünümü için kamera + fotoğraf kopyaları. Sahibi: C.

Arayüzde "Fotoğrafla" modu modeli her fotoğrafın OTURTULMUŞ kamerasından, fotoğrafın üstüne çizer;
böylece model ile fotoğraf aynı açı, aynı uzaklık ve aynı odakla karşılaştırılır (görüntüleyicinin
standart kamerası 45 cm'den, baş dik bakar; fotoğraftaki kişi farklı uzaklıkta/eğik olabilir).

Yazılanlar (iş klasörü):
  cameras.json   {"views": {<ad>: {"photo", "w", "h", "fov", "position", "target", "up"}}}
                 Three.js: PerspectiveCamera(fov dikey derece, aspect w/h), position, up, lookAt(target).
  photo_<ad>.jpg fotoğrafın EXIF yönü düzeltilmiş, en çok MAX_PX'lik kopyası (HEIC tarayıcıda açılmaz;
                 oturtma da bu piksel düzleminde yapıldı).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

MAX_PX = 1600
VIEWS = ("front", "right45", "left45", "right90", "left90", "top", "bottom")


def write(job_dir: Path, inputs: dict, fitted: dict, profiles: dict | None = None) -> dict:
    import cv2

    from core.landmarks import load_rgb

    cams = {}
    for src in (fitted, profiles or {}):
        for a in VIEWS:
            if f"cam_{a}" in src and a not in cams:
                cams[a] = (np.asarray(src[f"cam_{a}"], np.float64), float(src[f"f_{a}"]))
    out = {}
    for a, (Rt, f) in cams.items():
        if a not in inputs:
            continue
        rgb = load_rgb(Path(inputs[a]))[0]
        h, w = rgb.shape[:2]
        k = min(1.0, MAX_PX / max(h, w))
        small = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else rgb
        name = f"photo_{a}.jpg"
        cv2.imwrite(str(job_dir / name), cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        R, t = Rt[:, :3], Rt[:, 3]
        C = -R.T @ t                                   # kamera merkezi (dünya, m)
        fwd = R.T @ np.array([0.0, 0.0, -1.0])         # kamera −Z'ye bakar
        up = R.T @ np.array([0.0, 1.0, 0.0])
        out[a] = {"photo": name, "w": int(w), "h": int(h), "fov": math.degrees(2 * math.atan(h / 2 / f)),
                  "position": C.tolist(), "target": (C + 0.5 * fwd).tolist(), "up": up.tolist()}
    (job_dir / "cameras.json").write_text(json.dumps({"views": out}, indent=1), encoding="utf-8")
    return out
