"""Adım 2: FLAME'i üç fotoğrafa birlikte oturtma. Sahibi: A.

Başlangıç: ortalama FLAME yüzü (betas = 0), her kameranın açısı MediaPipe yaw'ından (RESEARCH §4 karar 2).
Optimize edilenler: ortak betas (shape), nötre yakın expr, fotoğraf başına kamera (R, t, f).
Kayıp: landmark izdüşüm hatası (core.flame.embedding) + betas/expr regularizasyonu.
Ölçek: iris çapı ~11.7 mm (config.IRIS_DIAMETER_MM) ile kontrol.
Sonunda kafa kanonik poza hizalanır (CONTRACT §2, ROADMAP 2.2).

Dönüş: {"verts": (5023, 3) m, "betas": (n,), "expr": (m,),
        "cam_<ad>": (3, 4) [R|t], "f_<ad>": () odak uzaklığı (piksel)}
"""
from __future__ import annotations


def fit_multiview(lms: dict, flame) -> dict:
    raise NotImplementedError("TODO(A): çok görünümlü FLAME fitting")
