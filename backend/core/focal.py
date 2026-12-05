"""Adım 1b: odak uzaklığı (EXIF yoksa tahmin). Sahibi: C.

Neden: f = f35/36 · max(h, w) sabit; WhatsApp/ekran görüntüsü/üretilmiş görüntüde EXIF yok ve varsayılan
26 mm (telefon ana kamerası, kol boyu uzaklık). Fotoğraf uzaktan/yakınlaştırarak çekildiyse kamera çok
yakın sanılır; yakın kamerada yüzün yanları küçük görünür, model bunu karşılamak için yanak ve çeneyi
genişletir → zayıf yüz şişman çıkar (test: çene 150 mm → doğru odakta 126 mm).

Yöntem: EXIF varsa o (tek bir fotoğrafta bile varsa hepsine; aynı telefon). Yoksa CANDIDATES odakları
için oturtma + yüz çevresi çalıştırılır; puan = her görünümde yüz çevresi siluet hatası (oturtmadan sonra
ve yüz çevresinden sonra, yüz boyuna oranla) ortalaması. Landmark hatası odağa neredeyse duyarsız
(MediaPipe noktaları yüzün içinde); dış çizgi ise perspektife çok duyarlı.
En düşük puanlı odak seçilir; puanı en iyiye çok yakın (TIE) daha küçük odak varsa o (telefon olasılığı).

Dönüş: {"f35": mm, "exif": 0/1, "score_<mm>": puan (EXIF yoksa)}
"""
from __future__ import annotations

import numpy as np

CANDIDATES = (26.0, 35.0, 50.0, 70.0, 100.0, 140.0)
TIE = 0.05            # en iyi puanın %5'i içindeki daha küçük odak tercih edilir


def exif_f35(inputs: dict, views) -> float | None:
    from core.landmarks import load_rgb

    for a in views:
        if a in inputs:
            f35 = load_rgb(inputs[a])[1]
            if f35:
                return float(f35)
    return None


def apply(lms: dict, f35: float) -> dict:
    """lms'teki her görünümün odak uzaklığını (piksel) f35'e göre yeniden yazar."""
    out = dict(lms)
    for k in lms:
        if k.endswith("_hw"):
            a = k[:-3]
            out[f"{a}_f"] = np.float32(f35 / 36.0 * float(max(lms[k])))
    return out


def _score(fc: dict, lms: dict, views) -> float:
    s = []
    for a in views:
        pts = lms[f"{a}_pts"]
        span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        for k in ("face_sil_before_", "face_sil_after_"):
            if f"{k}{a}" in fc:
                s.append(float(fc[f"{k}{a}"]) / span * 100)
    return float(np.mean(s)) if s else float("inf")


def choose(lms: dict, inputs: dict, flame) -> dict:
    from core import face_contour, fit

    views = [k[:-4] for k in lms if k.endswith("_pts")]
    f35 = exif_f35(inputs, views)
    if f35:
        return {"f35": np.float32(f35), "exif": np.int8(1)}
    out = {"exif": np.int8(0)}
    scores = {}
    for c in CANDIDATES:
        lc = apply(lms, c)
        fitted = fit.fit_multiview(lc, flame)
        fc = face_contour.refine(fitted, lc, inputs, flame)
        scores[c] = _score(fc, lc, views)
        out[f"score_{int(c)}"] = np.float32(scores[c])
    best = min(scores.values())
    pick = min(c for c, s in scores.items() if s <= best * (1 + TIE))
    print("[focal] EXIF yok; puanlar " + ", ".join(f"{int(c)} mm {s:.2f}" for c, s in scores.items()) + f" → {int(pick)} mm")
    out["f35"] = np.float32(pick)
    return out
