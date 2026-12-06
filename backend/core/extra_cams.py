"""Üstten / alttan fotoğrafların kamerası (yalnız doku ve karşılaştırma için). Sahibi: C.

Neden: gizli test setinde ön + iki çapraz + iki profil yanında üstten ve alttan fotoğraf da var. Alttan
fotoğraf burun deliklerini, kolumellayı ve çene altını doğrudan görür; bu yerler ön/çapraz fotoğraflarda
yatık ya da hiç görünmediği için dokuda tahminle dolduruluyordu (açık renkli delik, çene altında leke).

Yöntem: yüz şekli değişmez (profillerdeki gibi; eğik baş MediaPipe'ı yanıltırsa yüz bozulmasın). Son modelin
MediaPipe↔FLAME noktaları (core/flame embedding) ile fotoğraftaki noktalar arasında PnP (RANSAC + iteratif).
Odak diğer fotoğraflarla aynı. Kamera kabul ölçütleri: yeterli iç nokta, ortanca izdüşüm hatası yüz
boyunun ERR_MAX'ı altında, kamera beklenen tarafta (alttan: burun ucunun altında; üstten: üstünde).

Dönüş: {"cam_<ad>": (3, 4) [R|t] (OpenGL kuralı, fit.py ile aynı), "f_<ad>": (), "err_<ad>": () px}
"""
from __future__ import annotations

import numpy as np

EXTRA_VIEWS = ("top", "bottom")
RANSAC_PX = 0.02        # yüz boyuna oranla iç nokta eşiği
ERR_MAX = 0.025         # yüz boyuna oranla kabul edilen ortanca hata
MIN_INLIERS = 30
TIP = 3564
_FLIP = np.diag([1.0, -1.0, -1.0])   # OpenCV kamera (y aşağı, +z ileri) ↔ OpenGL (y yukarı, −z ileri)


def estimate(verts: np.ndarray, faces: np.ndarray, lms: dict) -> dict:
    import cv2

    from app import config
    from core.flame import embedding as emb_mod

    emb = emb_mod.load(config.MP_EMBEDDING, faces)
    X = (verts[emb.vert_idx] * emb.bary[..., None]).sum(1).astype(np.float64)
    out = {}
    for a in EXTRA_VIEWS:
        if f"{a}_pts" not in lms:
            continue
        pts = np.asarray(lms[f"{a}_pts"], np.float64)
        h, w = (float(x) for x in lms[f"{a}_hw"])
        f = float(lms[f"{a}_f"])
        span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        uv = pts[emb.mp_idx]
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, uv, K, None, reprojectionError=RANSAC_PX * span,
                                                 iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < MIN_INLIERS:
            print(f"[extra_cams] {a}: kamera bulunamadı")
            continue
        i = inl[:, 0]
        ok, rvec, tvec = cv2.solvePnP(X[i], uv[i], K, None, rvec, tvec, useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        Rcv = cv2.Rodrigues(rvec)[0]
        Rt = np.concatenate([_FLIP @ Rcv, (_FLIP @ tvec).reshape(3, 1)], 1)
        pc = X @ Rt[:, :3].T + Rt[:, 3]
        proj = np.stack([w / 2 + f * pc[:, 0] / -pc[:, 2], h / 2 - f * pc[:, 1] / -pc[:, 2]], 1)
        err = float(np.median(np.linalg.norm(proj[i] - uv[i], axis=1)))
        C = -Rt[:, :3].T @ Rt[:, 3]
        below = C[1] < verts[TIP, 1]
        side_ok = below if a == "bottom" else not below
        if not ok or err > ERR_MAX * span or not side_ok or (pc[:, 2] > 0).any():
            print(f"[extra_cams] {a}: kamera reddedildi (hata {err:.1f} px, taraf {'uygun' if side_ok else 'ters'})")
            continue
        out[f"cam_{a}"] = Rt.astype(np.float32)
        out[f"f_{a}"] = np.float32(f)
        out[f"err_{a}"] = np.float32(err)
    return out
