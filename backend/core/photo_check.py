"""Adım 1a: fotoğraf kalitesi ve poz kontrolü (F2). Sahibi: B.

Uyarılar teknik olmayan Türkçe olmalı (rapor 7.1): "Yüz bulunamadı", "Fotoğraf bulanık",
"Başınızı biraz daha sağa çevirin" gibi.

Hata (ok=False, model üretilmez) yalnız model hiç yapılamayacaksa: zorunlu fotoğraf eksik,
dosya açılamıyor ya da ön fotoğrafta yüz yok. Bulanıklık, açı, uzaklık yalnız uyarıdır:
oturtma bunlarla da çalışır (robust_test), kullanıcıyı gereksiz yere durdurmayız.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from app import config

# Ölçümler outputs/robust_test ve data/test üzerinde (keskin telefon fotoğrafı ≈ 100–130,
# düşük çözünürlük ≈ 25–37, yüz genişliğinin %0.5'i kadar Gauss bulanıklığı ≈ 6–14, %1 ≈ 1–4).
BLUR_SIZE = 192           # yüz kırpıntısı bu genişliğe ölçeklenir → ölçü çözünürlükten bağımsız
BLUR_MIN = 5.0            # kontrast normalize Laplacian varyansı ×1000; altı "bulanık"
FACE_MIN_RATIO = 0.15     # yüz genişliği / fotoğraf genişliği (testlerde ≈ 0.30–0.34)
FACE_MIN_PX = 100         # yüz genişliği piksel (testlerde ≈ 130–410, 141 px'te model sorunsuz)
CROSS_MIN_YAW = 15        # çaprazda |yaw| bunun altındaysa baş hiç dönmemiş sayılır (yön belirsiz)


PROFILE_SEEN_YAW = 45   # bu açının üstündeki yüz, 90° alanında profil sayılır


def check_all(inputs: dict[str, Path], landmarker) -> dict:
    """Dönüş (CONTRACT §5):
    {"ok": bool, "photos": {"front": {"ok": bool, "yaw_deg": float, "blur": float, "messages": [str]}, ...}}
    ok=False → pipeline 422 döner, model üretilmez.
    """
    photos = {}
    for name in config.REQUIRED_PHOTOS:
        if name not in inputs:
            photos[name] = _result(False, msg=_MISSING[name])

    if landmarker is None:
        from core import landmarks

        landmarker = landmarks.create_landmarker()
    for name, path in inputs.items():
        if name == "video":
            continue
        photos[name] = _check_one(name, Path(path), landmarker)

    _check_cross_sides(photos)
    return {"ok": all(p["ok"] for p in photos.values()), "photos": photos}


def _result(ok: bool, yaw=None, blur=None, msg: str | None = None) -> dict:
    return {"ok": ok, "yaw_deg": yaw, "blur": blur, "messages": [msg] if msg else []}


def _check_one(name: str, path: Path, landmarker) -> dict:
    import cv2
    import mediapipe as mp

    from core import landmarks

    try:
        rgb, _ = landmarks.load_rgb(path)
    except Exception:  # noqa: BLE001  — bozuk / desteklenmeyen dosya
        return _result(False, msg="Fotoğraf açılamadı, başka bir fotoğraf seçin.")
    h, w = rgb.shape[:2]
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if not res.face_landmarks:
        if name == "front":
            return _result(False, msg="Ön fotoğrafta yüz bulunamadı. Yüzünüz tam görünecek şekilde, "
                                      "aydınlık bir yerde tekrar çekin.")
        if name in ("right45", "left45"):
            return _result(True, msg="Bu fotoğrafta yüz bulunamadı; model diğer fotoğraflarla yapılacak. "
                                     "Daha iyi sonuç için tekrar çekebilirsiniz.")
        return _result(True)   # 90° profil: MediaPipe tam profilde yüz bulamaz, bu normal

    pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float32)
    R = np.array(res.facial_transformation_matrixes[0])[:3, :3]
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))   # landmarks.detect_all ile aynı
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = _sharpness(gray, pts)
    face_w = float(np.ptp(pts[:, 0]))

    msgs = []
    if face_w < FACE_MIN_PX or face_w / w < FACE_MIN_RATIO:
        msgs.append("Yüzünüz fotoğrafta küçük kalmış. Telefonu yüzünüze yaklaştırın.")
    if blur < BLUR_MIN:
        msgs.append("Fotoğraf bulanık görünüyor. Telefonu sabit tutup tekrar çekin.")
    msgs += _yaw_messages(name, yaw)
    return {"ok": True, "yaw_deg": round(yaw, 1), "blur": round(blur, 1), "messages": msgs}


def _sharpness(gray: np.ndarray, pts: np.ndarray) -> float:
    """Yüz kırpıntısında kontrast normalize Laplacian varyansı. Karanlık ama net fotoğraf
    düşük çıkmasın diye kırpıntı sıfır ortalama / birim sapmaya çekilir."""
    import cv2

    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    m = 0.05 * (x1 - x0)
    c = gray[max(0, int(y0 - m)):max(1, int(y1 + m)), max(0, int(x0 - m)):max(1, int(x1 + m))].astype(np.float32)
    if c.shape[0] < 8 or c.shape[1] < 8:
        return 0.0
    sc = BLUR_SIZE / c.shape[1]
    c = cv2.resize(c, (BLUR_SIZE, max(8, int(c.shape[0] * sc))),
                   interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    c = (c - c.mean()) / (c.std() + 1e-6)
    return float(cv2.Laplacian(c, cv2.CV_32F).var() * 1000)


def _side(yaw: float) -> str:
    # MediaPipe: baş kişinin SAĞINA dönükse yaw negatif (landmarks.py)
    return "sağa" if yaw < 0 else "sola"


def _yaw_messages(name: str, yaw: float) -> list[str]:
    exp = config.EXPECTED_YAW_DEG.get(name)
    if exp is None:
        return []
    tol = config.YAW_TOLERANCE_DEG
    a = abs(yaw)
    if exp == 0:
        if a > tol:
            return [f"Kameraya tam karşıdan bakın (başınız biraz {_side(yaw)} dönük)."]
        return []
    want = abs(exp)
    if a < CROSS_MIN_YAW:
        # Hiç dönmemiş: etiketten beklenen yönü söyle
        return [f"Başınızı yaklaşık {want}° {_side(exp)} çevirin; bu fotoğraf neredeyse karşıdan çekilmiş."]
    # Yön etiketle ters olabilir (CONTRACT §3: oturtma yaw işaretinden bulur) → yalnız büyüklüğe bak
    # MediaPipe tam profilde yaw'ı ~50–60° sanır (2026-12-06 ölçümü); 90° fotoğrafa bu yüzden "daha çevirin" denmez
    if a < want - tol and not (want == 90 and a >= PROFILE_SEEN_YAW):
        return [f"Başınızı biraz daha {_side(yaw)} çevirin."]
    if a > want + tol and want < 90:
        return ["Başınızı biraz daha az çevirin; iki gözünüz de görünsün."]
    return []


def _check_cross_sides(photos: dict) -> None:
    """İki çapraz aynı tarafa dönükse (ör. aynı fotoğraf iki kez) uyar; etiketlerin ters olması sorun değil."""
    a, b = photos.get("right45"), photos.get("left45")
    if not a or not b or a["yaw_deg"] is None or b["yaw_deg"] is None:
        return
    ya, yb = a["yaw_deg"], b["yaw_deg"]
    if abs(ya) < CROSS_MIN_YAW or abs(yb) < CROSS_MIN_YAW or (ya < 0) != (yb < 0):
        return
    msg = (f"İki çapraz fotoğrafta da başınız {_side(ya)} dönük. Birini diğer tarafa dönerek çekin; "
           "yoksa yüzün bir yanı tahminle tamamlanır.")
    for p in (a, b):
        p["messages"].append(msg)


_MISSING = {
    "front": "Ön fotoğraf yüklenmedi.",
    "right45": "Sağ çapraz fotoğraf yüklenmedi.",
    "left45": "Sol çapraz fotoğraf yüklenmedi.",
}
