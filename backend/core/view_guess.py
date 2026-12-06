"""Toplu yüklenen fotoğrafları açılara yerleştirir (yükleme ekranı). Sahibi: C.

Her fotoğraf için MediaPipe yaw/pitch ölçülür; yüz bulunamazsa (tam profilde olağan) fotoğraf profil sayılır ve
yönü siluetten tahmin edilir: profilde ten bölgesi saçın burun tarafında kalır. Sonra boş açılara en düşük toplam
maliyetli eşleme seçilir (en çok 7 fotoğraf → en çok 5040 olasılık, kaba arama yeter).

Ölçümler (2026-12-06, 14 set): ön pitch −5…+10°, üstten +28°, alttan −41°. MediaPipe profilde yaw'ı ~50–56°
sanır; bu yüzden 45° ile 90° ayrımı aynı taraftaki fotoğrafların SIRASINA dayanır (kare maliyet bunu sağlar).
Yanlış yerleşen fotoğrafı kullanıcı ekranda sürükleyerek ya da açılır menüden düzeltir.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np

# açı: (beklenen yaw, beklenen pitch). Yaw işareti MediaPipe'ınki: baş kişinin SAĞINA dönükse negatif.
VIEWS = {
    "front": (0.0, 2.0), "right45": (-45.0, 2.0), "left45": (45.0, 2.0),
    "right90": (-90.0, 2.0), "left90": (90.0, 2.0), "top": (0.0, 30.0), "bottom": (0.0, -40.0),
}
PITCH_W = 1.5          # pitch farkı yaw'dan ağır: üst/alt ayrımı en güvenilir ölçüm
NO_FACE_COST = 4000.0  # yüzsüz fotoğrafın profil dışı bir açıya konması
WRONG_SIDE_COST = 3000.0
SIDE_MIN = 0.05        # siluet yön puanı bundan küçükse yön bilinmiyor
TILT_MIN = {"top": 15.0, "bottom": -20.0}   # üst/alt açıya yalnız belirgin eğik fotoğraf girer


def silhouette_side(rgb: np.ndarray) -> float:
    """< 0: ten saçın solunda → burun görüntüde sola bakar → sağ profil (right90). > 0: sol profil. ~0: bilinmiyor."""
    import cv2

    h, w = rgb.shape[:2]
    k = 400 / max(h, w)
    im = cv2.resize(rgb, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
    ycc = cv2.cvtColor(im, cv2.COLOR_RGB2YCrCb)
    skin = (ycc[..., 1] > 138) & (ycc[..., 1] < 180) & (ycc[..., 2] > 80) & (ycc[..., 2] < 130) & (ycc[..., 0] > 60)
    hair = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[..., 2] < 70
    band = slice(int(im.shape[0] * 0.1), int(im.shape[0] * 0.6))
    xs, xh = np.nonzero(skin[band])[1], np.nonzero(hair[band])[1]
    if len(xs) < 50 or len(xh) < 50:
        return 0.0
    return float((xs.mean() - xh.mean()) / im.shape[1])


def measure(path: Path, landmarker) -> dict:
    import mediapipe as mp

    from core import landmarks

    try:
        rgb, _ = landmarks.load_rgb(path)
    except Exception:  # noqa: BLE001
        return {"ok": False}
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return {"ok": True, "face": False, "side": round(silhouette_side(rgb), 3)}
    R = np.array(res.facial_transformation_matrixes[0])[:3, :3]
    return {"ok": True, "face": True,
            "yaw": round(math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0])))), 1),   # landmarks.py ile aynı
            "pitch": round(math.degrees(math.atan2(R[2, 1], R[2, 2])), 1)}


def _cost(m: dict, view: str) -> float:
    if not m.get("ok"):
        return 0.0                                  # açılamayan dosya: nereye konsa aynı, kullanıcı görür
    yaw0, pitch0 = VIEWS[view]
    if not m["face"]:
        if view not in ("right90", "left90"):
            return NO_FACE_COST
        s = m["side"]
        if abs(s) < SIDE_MIN:
            return 0.0
        return 0.0 if (s < 0) == (view == "right90") else WRONG_SIDE_COST
    gate = 0.0
    if view == "top" and m["pitch"] < TILT_MIN["top"] or view == "bottom" and m["pitch"] > TILT_MIN["bottom"]:
        gate = WRONG_SIDE_COST
    return gate + (m["yaw"] - yaw0) ** 2 + (PITCH_W * (m["pitch"] - pitch0)) ** 2


def assign(measures: list[dict], free: list[str]) -> list[str | None]:
    """measures[i] → açı adı (boş açı yetmezse None). En düşük toplam maliyet."""
    free = [v for v in free if v in VIEWS]
    n = len(measures)
    k = min(n, len(free))
    best, best_c = None, math.inf
    # Fazla fotoğraf varsa hangi k tanesinin yerleşeceği de aranır (n ≤ 7, free ≤ 7)
    for idx in itertools.combinations(range(n), k):
        for perm in itertools.permutations(free, k):
            c = sum(_cost(measures[i], v) for i, v in zip(idx, perm))
            if c < best_c:
                best, best_c = dict(zip(idx, perm)), c
    return [(best or {}).get(i) for i in range(n)]
