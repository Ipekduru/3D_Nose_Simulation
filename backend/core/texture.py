"""Adım 4: UV doku. Sahibi: B.

Her fotoğrafı UV'ye izdüşür (fit'teki kameralarla). Ağırlık = cos(normal, bakış) × görünürlük
(Open3D RaycastingScene). Görünümler arası renk eşitleme, kenar harmanlama,
boşluklar cv2.inpaint / ortalama ten rengi. FLAME'in hazır albedo'su KULLANILMAZ (ticari değil).
UV: config.FLAME_UV (vt, ft); yoksa xatlas ile bir kez üretilip oraya kaydedilir.

Dönüş: {"image": (H, W, 3) uint8, "vt": (M, 2), "ft": (F, 3)}
"""
from __future__ import annotations


def bake(verts, faces, fitted: dict, inputs: dict) -> dict:
    raise NotImplementedError("TODO(B): çok görünümlü doku")


def bake_front_only(verts, faces, fitted: dict, inputs: dict) -> dict:
    """Güvenli mod: yalnız ön fotoğraftan izdüşüm. bake() çökerse pipeline bunu çağırır."""
    raise NotImplementedError("TODO(B): ön fotoğraftan doku")
