"""Adım 4: UV doku. Sahibi: B.

Her fotoğrafı UV'ye izdüşür (fit'teki kameralarla). Ağırlık = cos(normal, bakış) × görünürlük
(Open3D RaycastingScene). Görünümler arası renk eşitleme, kenar harmanlama,
boşluklar cv2.inpaint / ortalama ten rengi. FLAME'in hazır albedo'su KULLANILMAZ (ticari değil).
UV: config.FLAME_UV (vt, ft); yoksa xatlas ile bir kez üretilip oraya kaydedilir.

GEÇİCİ İLK SÜRÜM (A yazdı, B hazır olana kadar akış model üretebilsin diye):
  - UV: xatlas, FLAME şablonundan bir kez → assets/flame/uv.npz
  - Her doku pikseli → 3B nokta → her fotoğrafa izdüşüm; görünürlük ışın testiyle
  - Renk = görünümlerin cos^WEIGHT_POW ağırlıklı ortalaması; hiç görünmeyen yer = ortalama ten rengi
  - YOK (B'ye): görünümler arası renk/pozlama eşitleme, dikiş harmanlama, inpaint
Dönüş: {"image": (H, W, 3) uint8, "vt": (M, 2), "ft": (F, 3)}
"""
from __future__ import annotations

import numpy as np

TEX_SIZE = 1024
WEIGHT_POW = 4.0        # yüksek → her piksel en dik bakan fotoğraftan (daha az bulanık, dikiş daha belirgin)
MIN_COS = 0.15          # bundan yatık bakılan yüzey o fotoğraftan renk almaz
UV_PAD_PX = 4           # UV adalarının kenarı dışına renk taşırma (filtre dikişleri için)


def bake(verts, faces, fitted: dict, inputs: dict) -> dict:
    """Tüm fotoğraflardan doku."""
    return _bake(verts, faces, fitted, inputs, views=None)


def bake_front_only(verts, faces, fitted: dict, inputs: dict) -> dict:
    """Güvenli mod: yalnız ön fotoğraftan izdüşüm. bake() çökerse pipeline bunu çağırır."""
    return _bake(verts, faces, fitted, inputs, views=["front"])


def uv_layout(faces) -> tuple[np.ndarray, np.ndarray]:
    """(vt (M, 2) 0..1, ft (F, 3)); FLAME topolojisi sabit → bir kez üretilip saklanır."""
    from app import config

    faces = np.asarray(faces, np.int64)
    if config.FLAME_UV.exists():
        d = np.load(config.FLAME_UV)
        if d["ft"].shape == faces.shape:
            return d["vt"].astype(np.float32), d["ft"].astype(np.int64)
    import xatlas

    vt_template = np.load(config.FLAME_NPZ)["v_template"].astype(np.float32)
    vmapping, ft, vt = xatlas.parametrize(vt_template, faces.astype(np.uint32))
    ft = ft.astype(np.int64)
    if not np.array_equal(vmapping[ft], faces):        # export köşe eşlemesi yüz sırasının korunmasına dayanır
        raise RuntimeError("xatlas yüz sırasını değiştirdi")
    np.savez(config.FLAME_UV, vt=vt.astype(np.float32), ft=ft)
    return vt.astype(np.float32), ft


def _texel_points(verts, faces, vt, ft, size):
    """Her dolu doku pikseli için (y, x, yüz id, 3B nokta)."""
    import cv2

    fid_img = np.full((size, size), -1, np.int32)
    uvp = vt[ft] * size - 0.5                                  # piksel merkezleri
    uvp[..., 1] = size - 1 - uvp[..., 1]                       # UV v yukarı, görüntü y aşağı
    pts = np.round(uvp * 4).astype(np.int32)
    for i in range(len(ft)):
        cv2.fillConvexPoly(fid_img, pts[i], int(i), shift=2)
    ys, xs = np.nonzero(fid_img >= 0)
    fid = fid_img[ys, xs]
    a, b, c = uvp[fid, 0], uvp[fid, 1], uvp[fid, 2]
    p = np.stack([xs, ys], 1).astype(np.float64)
    v0, v1, v2 = b - a, c - a, p - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    bary = np.clip(np.stack([1 - l1 - l2, l1, l2], 1), 0, 1)
    bary /= bary.sum(1, keepdims=True)
    P = (verts[faces[fid]] * bary[..., None]).sum(1)
    return ys, xs, fid, P


def _bilinear(img, u, v):
    """img (H, W, 3) float, u/v piksel (0 ≤ u < W−1) → (N, 3)."""
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = (u - x0)[:, None], (v - y0)[:, None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)


def _bake(verts, faces, fitted, inputs, views=None):
    import cv2
    import open3d as o3d

    from core.landmarks import load_rgb

    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)
    vt, ft = uv_layout(faces)
    ys, xs, fid, P = _texel_points(verts, faces, vt, ft, TEX_SIZE)

    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    N = fn[fid]

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(verts.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))

    acc = np.zeros((len(P), 3))
    wsum = np.zeros(len(P))
    names = [a for a in (views or inputs) if a in inputs and f"cam_{a}" in fitted]
    if not names:
        raise ValueError("Doku için kamerası olan fotoğraf yok")
    for a in names:
        Rt = np.asarray(fitted[f"cam_{a}"], np.float64)
        f = float(fitted[f"f_{a}"])
        R, t = Rt[:, :3], Rt[:, 3]
        C = -R.T @ t                                           # kamera merkezi (dünya)
        d = C - P
        dist = np.linalg.norm(d, axis=1)
        d /= dist[:, None]
        cos = (N * d).sum(1)
        ok = np.where(cos > MIN_COS)[0]
        # Görünürlük: noktadan kameraya ışın; arada başka yüzey varsa gizli
        rays = o3d.core.Tensor(np.concatenate([P[ok] + d[ok] * 1e-4, d[ok]], 1).astype(np.float32))
        hit = scene.cast_rays(rays)["t_hit"].numpy()
        vis = ok[~np.isfinite(hit) | (hit > dist[ok] - 2e-3)]
        img = load_rgb(inputs[a])[0].astype(np.float32)
        h, w = img.shape[:2]
        pc = P[vis] @ R.T + t
        z = np.maximum(-pc[:, 2], 1e-6)
        u = (w / 2 + f * pc[:, 0] / z).astype(np.float32)
        v = (h / 2 - f * pc[:, 1] / z).astype(np.float32)
        inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        col = _bilinear(img, u[inside], v[inside])
        idx = vis[inside]
        wgt = cos[idx] ** WEIGHT_POW
        acc[idx] += col * wgt[:, None]
        wsum[idx] += wgt

    seen = wsum > 0
    col = np.zeros((len(P), 3))
    col[seen] = acc[seen] / wsum[seen, None]
    skin = np.median(col[seen], 0) if seen.any() else np.array([200.0, 160.0, 140.0])
    col[~seen] = skin

    tex = np.zeros((TEX_SIZE, TEX_SIZE, 3), np.uint8)
    tex[ys, xs] = np.clip(col, 0, 255).astype(np.uint8)
    filled = np.zeros((TEX_SIZE, TEX_SIZE), np.uint8)
    filled[ys, xs] = 1
    for _ in range(UV_PAD_PX):                                 # ada kenarlarını dışa doğru uzat
        grow = cv2.dilate(tex, np.ones((3, 3), np.uint8))
        ring = (cv2.dilate(filled, np.ones((3, 3), np.uint8)) > 0) & (filled == 0)
        tex[ring] = grow[ring]
        filled[ring] = 1
    tex[filled == 0] = np.clip(skin, 0, 255).astype(np.uint8)
    return {"image": tex, "vt": vt, "ft": ft,
            "seen_ratio": np.float32(seen.mean()), "views_used": np.array(names)}
