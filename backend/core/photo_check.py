"""Adım 1a: fotoğraf kalitesi ve poz kontrolü (F2). Sahibi: B.

Uyarılar teknik olmayan Türkçe olmalı (rapor 7.1): "Yüz bulunamadı", "Fotoğraf bulanık",
"Başınızı biraz daha sağa çevirin" gibi.
"""
from __future__ import annotations

from pathlib import Path

from app import config


def check_all(inputs: dict[str, Path], landmarker) -> dict:
    """Dönüş (CONTRACT §5):
    {"ok": bool, "photos": {"front": {"ok": bool, "yaw_deg": float, "blur": float, "messages": [str]}, ...}}
    ok=False → pipeline 422 döner, model üretilmez.
    """
    photos = {}
    for name in config.REQUIRED_PHOTOS:
        if name not in inputs:
            photos[name] = {"ok": False, "yaw_deg": None, "blur": None, "messages": [_MISSING[name]]}
    # TODO(B): her fotoğraf için
    #   - yüz var mı (landmarker)            → "Fotoğrafta yüz bulunamadı."
    #   - bulanıklık: cv2.Laplacian(gri).var() eşik altında → "Fotoğraf bulanık, tekrar çekin."
    #   - yaw ~ config.EXPECTED_YAW_DEG[name] ± YAW_TOLERANCE_DEG → "Başınızı biraz daha ... çevirin."
    #   - yüz kadrajın küçük bir kısmıysa → "Telefonu yüzünüze yaklaştırın."
    for name in inputs:
        photos.setdefault(name, {"ok": True, "yaw_deg": None, "blur": None, "messages": []})
    return {"ok": all(p["ok"] for p in photos.values()), "photos": photos}


_MISSING = {
    "front": "Ön fotoğraf yüklenmedi.",
    "right45": "Sağ çapraz fotoğraf yüklenmedi.",
    "left45": "Sol çapraz fotoğraf yüklenmedi.",
}
