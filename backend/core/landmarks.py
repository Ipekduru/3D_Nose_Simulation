"""Adım 1b: MediaPipe Face Landmarker, iris, baş açısı. Sahibi: B.

Dönüş: dict[str, np.ndarray], her fotoğraf için önekli anahtarlar:
  "<ad>_pts"   (478, 2) piksel koordinatı
  "<ad>_z"     (478,)   MediaPipe göreli derinliği
  "<ad>_iris"  (2,)     iki iris çapı, piksel  → ölçek (config.IRIS_DIAMETER_MM)
  "<ad>_yaw"   ()       derece, MediaPipe'ın ham işareti: baş kişinin SAĞINA dönükse NEGATİF
                        (test 5.12: sağa dönük ≈ −41°). config.EXPECTED_YAW_DEG bununla uyumlu.
                        Kamera azimutu (CONTRACT §3) = −yaw.
  "<ad>_hw"    (2,)     görüntü yükseklik, genişlik
  "<ad>_f"     ()       odak uzaklığı tahmini (piksel); EXIF'te 35 mm eşdeğeri varsa ondan
Yüz bulunamayan fotoğraf (ör. tam profil) sözlüğe eklenmez; oturtma onu atlar.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from app import config

os.environ.setdefault("GLOG_minloglevel", "2")

DEFAULT_F35_MM = 26.0   # telefon ana kamerası tipik 35 mm eşdeğeri


def create_landmarker():
    """pipeline.warmup() bir kez çağırır."""
    from mediapipe.tasks.python import BaseOptions, vision

    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(config.MP_TASK)),
        output_facial_transformation_matrixes=True,
        num_faces=1,
    ))


def load_rgb(path: Path):
    """EXIF yönü düzeltilmiş RGB dizi + 35 mm eşdeğeri odak (yoksa None)."""
    from PIL import Image, ImageOps

    im = Image.open(path)
    f35 = None
    try:
        f35 = im.getexif().get_ifd(0x8769).get(41989)   # FocalLengthIn35mmFilm
    except Exception:  # noqa: BLE001
        pass
    rgb = np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(im).convert("RGB")))
    return rgb, (float(f35) if f35 else None)


def detect_all(inputs: dict[str, Path], landmarker) -> dict:
    # Video varsa burada kare seçimi yapılmaz; o iş nose_contour / nose_vggt'de.
    import mediapipe as mp

    if landmarker is None:
        landmarker = create_landmarker()
    out: dict = {}
    for name, path in inputs.items():
        if name == "video":
            continue
        rgb, f35 = load_rgb(Path(path))
        h, w = rgb.shape[:2]
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            continue
        lm = res.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lm], np.float32)
        R = np.array(res.facial_transformation_matrixes[0])[:3, :3]
        yaw = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
        out[f"{name}_pts"] = pts
        out[f"{name}_z"] = np.array([p.z * w for p in lm], np.float32)
        out[f"{name}_iris"] = np.array([np.linalg.norm(pts[469] - pts[471]),
                                        np.linalg.norm(pts[474] - pts[476])], np.float32)
        out[f"{name}_yaw"] = np.float32(yaw)
        out[f"{name}_hw"] = np.array([h, w], np.float32)
        out[f"{name}_f"] = np.float32((f35 or DEFAULT_F35_MM) / 36.0 * max(h, w))
    return out
