"""Adım 1b: MediaPipe Face Landmarker, iris, baş açısı. Sahibi: B.

Dönüş: dict[str, np.ndarray], her fotoğraf için önekli anahtarlar:
  "<ad>_pts"   (478, 2) piksel koordinatı
  "<ad>_z"     (478,)   MediaPipe göreli derinliği
  "<ad>_iris"  (2,)     sol/sağ iris çapı, piksel  → ölçek (config.IRIS_DIAMETER_MM)
  "<ad>_yaw"   ()       derece; işaret CONTRACT §3'e göre (+ = kişinin solu görünür)
  "<ad>_hw"    (2,)     görüntü yükseklik, genişlik
"""
from __future__ import annotations

from pathlib import Path

from app import config


def create_landmarker():
    """pipeline.warmup() bir kez çağırır. TODO(B):
    mediapipe.tasks.python.vision.FaceLandmarker, model: config.MP_TASK,
    output_facial_transformation_matrixes=True, num_faces=1.
    """
    raise NotImplementedError


def detect_all(inputs: dict[str, Path], landmarker) -> dict:
    # TODO(B): video varsa burada kare seçimi yapılmaz; o iş nose_vggt'de.
    raise NotImplementedError("TODO(B): MediaPipe ile 478 nokta + iris + yaw")
