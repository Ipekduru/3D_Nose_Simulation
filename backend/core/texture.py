"""Adım 4: UV doku. Sahibi: B.

Her fotoğrafı UV'ye izdüşür (fit'teki kameralarla). Ağırlık = cos(normal, bakış) × görünürlük
(Open3D RaycastingScene). Görünümler arası renk eşitleme, kenar harmanlama,
boşluklar cv2.inpaint / ortalama ten rengi. FLAME'in hazır albedo'su KULLANILMAZ (ticari değil).
UV: config.FLAME_UV (vt, ft); yoksa xatlas ile bir kez üretilip oraya kaydedilir.

GEÇİCİ İLK SÜRÜM (A yazdı, B hazır olana kadar akış model üretebilsin diye):
  - UV: xatlas, FLAME şablonundan bir kez → assets/flame/uv.npz
  - Her doku pikseli → 3B nokta → her fotoğrafa izdüşüm; görünürlük ışın testiyle
  - Renk = görünümlerin cos^WEIGHT_POW ağırlıklı ortalaması, görünürlük kenarında yumuşak rampa
  - Pozlama eşitleme: her fotoğraf ortak görülen yerde ön fotoğrafa uydurulur (kanal başına kazanç)
  - Arka plan reddi: düz duvar rengindeki örnekler alınmaz (model kişiden taştığı yer)
  - Alt boyun: ten tonuna uymayan örnek (tişört/yaka) alınmaz
  - Görünmeyen yer (tepe, ense): görünen renkler mesh üzerinde harmonik dolguyla yayılır
Dönüş: {"image": (H, W, 3) uint8, "vt": (M, 2), "ft": (F, 3)}
"""
from __future__ import annotations

import numpy as np

from app import config

# Çözünürlük config'ten (2048). Bütün kafa tek doku görselinde; 1024'te yüze ~1,9 doku pikseli/mm düşüyordu,
# telefon fotoğrafının (~4 px/mm ve üstü) yarısı → bulanık. 2048 + yüze ağırlıklı UV (uv_layout) → yüzde ~5,8 px/mm.
TEX_SIZE = int(config.TEXTURE_SIZE)
_PX = TEX_SIZE / 1024   # aşağıdaki piksel sabitleri 1024 için ayarlandı; aynı fiziksel boyutta kalsın diye ölçeklenir
FACE_UV_SCALE = 2.0     # UV'de yüzün kenar uzunluğu çarpanı (alanı ~4 kat); ense/kafa tepesi az ayrıntı ister
UV_CACHE = config.FLAME_UV.with_name("uv_yuz2x.npz")    # eski uv.npz (eşit yoğunluk) kullanılmaz
FRONT_PRIORITY_COS = (0.45, 0.75)   # ön cos ≥ 0.75: yalnız ön foto; ≤ 0.45: çaprazlar tam ağırlık; arası geçiş
                                    # (0.25/0.55 denendi: çene kenarında renk yamaları çıktı)
NOSE_FRONT_ONLY = True              # burun bölgesinde çaprazlar hiç renk vermez: çapraz fotoğraftaki burun deliği
                                    # karanlığı model burnunun kanadına boyanıyordu (kişi 2); ön görmezse dolgu
WEIGHT_POW = 4.0        # yüksek → her piksel en dik bakan fotoğraftan (daha az bulanık, dikiş daha belirgin)
MIN_COS = 0.15          # bundan yatık bakılan yüzey o fotoğraftan renk almaz
UV_PAD_PX = max(4, round(4 * _PX))   # UV adalarının kenarı dışına renk taşırma (filtre dikişleri için)
FEATHER_PX = 12.0 * _PX  # görünürlük kenarından bu kadar doku pikseli içeri doğru ağırlık 0→1 (dikiş yumuşatma)
BG_DIST = 14.0          # Lab: arka plan rengine bundan yakın örnek alınmaz (model kişiden taşmış)
BG_SPREAD = 12.0        # üst köşeler bundan dağınıksa arka plan düz değil → arka plan reddi kapalı
SEEN_FULL_W = 0.05      # toplam ağırlık bunun altındaysa dolgu rengiyle karışır
DIFFUSE_ITERS = 300
NECK_W0 = 0.3           # FLAME kök ağırlığı bundan büyük = alt boyun
NECK_AB_DIST = 12.0     # alt boyunda ten renk tonundan (Lab a,b) bundan uzak örnek alınmaz


def bake(verts, faces, fitted: dict, inputs: dict) -> dict:
    """Tüm fotoğraflardan doku."""
    return _bake(verts, faces, fitted, inputs, views=None)


def bake_front_only(verts, faces, fitted: dict, inputs: dict) -> dict:
    """Güvenli mod: yalnız ön fotoğraftan izdüşüm. bake() çökerse pipeline bunu çağırır."""
    return _bake(verts, faces, fitted, inputs, views=["front"])


def _face_uv_weight(v: np.ndarray) -> np.ndarray:
    """FLAME şablonunda yüz bölgesi (alından çeneye, önden görünen) 1, kafa arkası 0; yumuşak geçiş. v metre."""
    def sstep(e0, e1, x):
        t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    tip = v[np.argmax(v[:, 2])]
    d = np.sqrt(((v[:, 0] - tip[0]) / 0.075) ** 2 + ((v[:, 1] - (tip[1] + 0.012)) / 0.095) ** 2)
    return (1.0 - sstep(0.6, 1.5, d)) * sstep(tip[2] - 0.105, tip[2] - 0.065, v[:, 2])


def uv_layout(faces) -> tuple[np.ndarray, np.ndarray]:
    """(vt (M, 2) 0..1, ft (F, 3)); FLAME topolojisi sabit → bir kez üretilip saklanır.

    xatlas adaları 3B alanlarına göre yerleştirir. Yüze daha çok doku pikseli düşsün diye şablon yalnız
    UV hesabı için yüz bölgesinde FACE_UV_SCALE kat büyütülür (yumuşak geçişle). Doku pikselinin 3B noktası
    gerçek mesh'ten hesaplandığı için (_texel_points) şekil bozulmaz; yalnız piksel yoğunluğu değişir.
    Şablonda ölçüm (2048): yüz ve burun ~5,8 px/mm (eşit yoğunlukta 3,8), kafa arkası ~2,9.
    """
    faces = np.asarray(faces, np.int64)
    if UV_CACHE.exists():
        d = np.load(UV_CACHE)
        if d["ft"].shape == faces.shape:
            return d["vt"].astype(np.float32), d["ft"].astype(np.int64)
    import xatlas

    v = np.load(config.FLAME_NPZ)["v_template"].astype(np.float64)
    w = _face_uv_weight(v)
    tip = v[np.argmax(v[:, 2])]
    c = np.array([tip[0], tip[1] + 0.012, tip[2] - 0.09])     # yüzün arkasında, büyütme merkezi
    vw = (c + (v - c) * (1.0 + (FACE_UV_SCALE - 1.0) * w)[:, None]).astype(np.float32)
    vmapping, ft, vt = xatlas.parametrize(vw, faces.astype(np.uint32))
    ft = ft.astype(np.int64)
    if not np.array_equal(vmapping[ft], faces):        # export köşe eşlemesi yüz sırasının korunmasına dayanır
        raise RuntimeError("xatlas yüz sırasını değiştirdi")
    np.savez(UV_CACHE, vt=vt.astype(np.float32), ft=ft)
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
    return ys, xs, fid, P, bary


def _bilinear(img, u, v):
    """img (H, W, 3) float, u/v piksel (0 ≤ u < W−1) → (N, 3)."""
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = (u - x0)[:, None], (v - y0)[:, None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)


def _background_lab(img_rgb):
    """Düz arka plan rengi (Lab) — üst köşelerden; köşeler dağınıksa (karışık arka plan) None."""
    import cv2

    h, w = img_rgb.shape[:2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ph, pw = max(4, int(h * 0.08)), max(4, int(w * 0.15))
    patch = np.concatenate([lab[:ph, :pw].reshape(-1, 3), lab[:ph, -pw:].reshape(-1, 3)])
    med = np.median(patch, 0)
    if np.percentile(np.linalg.norm(patch - med, axis=1), 90) > BG_SPREAD:
        return None, lab
    return med, lab


def _diffuse_fill(n_verts, faces, fid, bary, col, alpha):
    """Görünen doku renklerini köşelere toplayıp görünmeyen köşelere mesh üzerinde yayar (harmonik dolgu).

    Dönüş: her doku pikseli için dolgu rengi (köşe renklerinin barisentrik karışımı).
    """
    import scipy.sparse as sp

    w = (bary * alpha[:, None]).reshape(-1)
    vi = faces[fid].reshape(-1)
    acc = np.zeros((n_verts, 3))
    ws = np.zeros(n_verts)
    np.add.at(acc, vi, np.repeat(col, 3, axis=0) * w[:, None])
    np.add.at(ws, vi, w)
    known = ws > 0.5
    vc = np.zeros((n_verts, 3))
    vc[known] = acc[known] / ws[known, None]
    vc[~known] = vc[known].mean(0) if known.any() else 180.0
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n_verts, n_verts)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    Wn = sp.diags(1.0 / np.maximum(deg, 1)) @ A
    unk = ~known
    for _ in range(DIFFUSE_ITERS):                             # Jacobi: bilinmeyen = komşu ortalaması
        vc[unk] = (Wn @ vc)[unk]
    return (vc[faces[fid]] * bary[..., None]).sum(1)


def _nose_texel_weight(faces, fid, bary):
    """Doku pikseli başına burun ağırlığı (0..1): FLAME 'nose' maskesi, kenarda bir halka yumuşak geçiş."""
    import pickle

    import scipy.sparse as sp

    n = int(faces.max()) + 1
    m = np.zeros(n)
    masks = pickle.load(open(config.FLAME_NPZ.parent / "FLAME_masks.pkl", "rb"), encoding="latin1")
    m[np.asarray(masks["nose"])] = 1.0
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    Wn = sp.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    m = np.maximum(m, Wn @ m)            # bir halka dışa yumuşak kenar
    return (m[faces[fid]] * bary).sum(1)


def _bake(verts, faces, fitted, inputs, views=None):
    import cv2
    import open3d as o3d

    from core.landmarks import load_rgb

    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)
    vt, ft = uv_layout(faces)
    ys, xs, fid, P, bary = _texel_points(verts, faces, vt, ft, TEX_SIZE)
    n = len(P)

    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    N = fn[fid]

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(verts.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))

    names = [a for a in (views or inputs) if a in inputs and f"cam_{a}" in fitted]
    if not names:
        raise ValueError("Doku için kamerası olan fotoğraf yok")

    # 1) Her fotoğraf için doku piksellerinin rengi ve ağırlığı (cos^p × görünürlük × arka plan değil)
    cols, wts, coss = {}, {}, {}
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
        rgb = load_rgb(inputs[a])[0]
        bg, lab = _background_lab(rgb)
        img = rgb.astype(np.float32)
        h, w = img.shape[:2]
        pc = P[vis] @ R.T + t
        z = np.maximum(-pc[:, 2], 1e-6)
        u = w / 2 + f * pc[:, 0] / z
        v = h / 2 - f * pc[:, 1] / z
        inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        idx, u, v = vis[inside], u[inside], v[inside]
        if bg is not None:                                     # modelin fotoğraftaki kişiden taşan yeri: duvar rengi
            keep = np.linalg.norm(_bilinear(lab, u, v) - bg, axis=1) > BG_DIST
            idx, u, v = idx[keep], u[keep], v[keep]
        c = np.zeros((n, 3))
        c[idx] = _bilinear(img, u, v)
        wv = np.zeros(n)
        wv[idx] = cos[idx] ** WEIGHT_POW
        # Görünürlük kenarında yumuşak geçiş: UV'de kenara uzaklıkla artan rampa
        m = np.zeros((TEX_SIZE, TEX_SIZE), np.uint8)
        m[ys[idx], xs[idx]] = 1
        ramp = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 3) / FEATHER_PX, 0, 1)[ys, xs]
        wts[a] = wv * (0.05 + ramp)
        cols[a] = c
        coss[a] = cos

    # 1a) Ön öncelik: ön fotoğrafın iyi gördüğü yerde (göz, kaş, burun, ağız) çaprazlar renk vermez.
    # Çaprazda gerçek burun uzak gözü/yanağı örter; model burnu birkaç mm farklıysa ışın testi orayı
    # "görünür" sayar ve burun rengi göze/yanağa boyanır, burun delikleri kanatlara taşır (kişi 2'de belirgin).
    # Çaprazlar yalnız önün yatık gördüğü yanlarda (yanak kenarı, kulak, çene köşesi) ve önün görmediği yerde kullanılır.
    if "front" in names:
        front_sees = wts["front"] > 0
        keep = np.clip((FRONT_PRIORITY_COS[1] - coss["front"]) / (FRONT_PRIORITY_COS[1] - FRONT_PRIORITY_COS[0]), 0, 1)
        if NOSE_FRONT_ONLY:
            keep = keep * (1.0 - _nose_texel_weight(faces, fid, bary))
            front_sees = front_sees | (keep < 1.0)
        for a in names:
            if a != "front":
                wts[a] = np.where(front_sees, wts[a] * keep, wts[a])

    # 1b) Alt boyun: ten rengine (renk tonu) uymayan örnekler (tişört, yaka, lanyard) alınmaz
    w0 = (np.load(config.FLAME_NPZ)["weights"][:, 0][faces[fid]] * bary).sum(1)   # FLAME kök eklemi = alt boyun
    neck = w0 > NECK_W0
    ref_a = "front" if "front" in names else names[0]
    face_t = (wts[ref_a] > 0.3) & ~neck
    if face_t.sum() > 1000:
        def ab(c):
            return cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8)[None], cv2.COLOR_RGB2LAB)[0, :, 1:].astype(np.float32)

        skin_ab = np.median(ab(cols[ref_a][face_t]), 0)
        for a in names:
            nk = np.where(neck & (wts[a] > 0))[0]
            if len(nk):
                bad = np.linalg.norm(ab(cols[a][nk]) - skin_ab, axis=1) > NECK_AB_DIST
                wts[a][nk[bad]] = 0.0

    # 2) Pozlama/renk eşitleme: her fotoğraf, ön fotoğrafla ortak görülen yerlerde ona uydurulur
    ref = "front" if "front" in names else names[0]
    gains = {}
    for a in names:
        both = (wts[a] > 0.2) & (wts[ref] > 0.2) if a != ref else np.zeros(n, bool)
        if both.sum() >= 500:
            g = np.median(cols[ref][both], 0) / np.maximum(np.median(cols[a][both], 0), 1.0)
            gains[a] = np.clip(g, 0.75, 1.33)
            cols[a] = cols[a] * gains[a]

    acc = np.zeros((n, 3))
    wsum = np.zeros(n)
    for a in names:
        acc += cols[a] * wts[a][:, None]
        wsum += wts[a]
    seen = wsum > 0
    col = np.zeros((n, 3))
    col[seen] = acc[seen] / wsum[seen, None]

    # 3) Görünmeyen yerler (tepe, ense, kulak arkası): görünenden mesh üzerinde yumuşak dolgu
    alpha = np.clip(wsum / SEEN_FULL_W, 0, 1)
    fill = _diffuse_fill(len(verts), faces, fid, bary, col, alpha)
    col = col * alpha[:, None] + fill * (1 - alpha[:, None])

    tex = np.zeros((TEX_SIZE, TEX_SIZE, 3), np.uint8)
    tex[ys, xs] = np.clip(col, 0, 255).astype(np.uint8)
    filled = np.zeros((TEX_SIZE, TEX_SIZE), np.uint8)
    filled[ys, xs] = 1
    for _ in range(UV_PAD_PX):                                 # ada kenarlarını dışa doğru uzat
        grow = cv2.dilate(tex, np.ones((3, 3), np.uint8))
        ring = (cv2.dilate(filled, np.ones((3, 3), np.uint8)) > 0) & (filled == 0)
        tex[ring] = grow[ring]
        filled[ring] = 1
    tex[filled == 0] = np.clip(np.median(col, 0), 0, 255).astype(np.uint8)
    out = {"image": tex, "vt": vt, "ft": ft, "seen_ratio": np.float32(seen.mean()), "views_used": np.array(names)}
    out.update({f"gain_{a}": np.float32(g) for a, g in gains.items()})
    return out
