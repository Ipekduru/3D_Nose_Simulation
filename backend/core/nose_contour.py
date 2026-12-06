"""Adım 3a (ana yol): burnu kişiye özgü yapma. Sahibi: A.

Oturtma (fit) yalnız 105 genel noktayla yapılır; bunların ~11'i burunda, bu yüzden burun
FLAME ortalamasına yakın kalır.

ANA YOL = refine() (dosyanın sonunda): ±45° fotoğraflarda burun ucu/sırtı arka plana karşı
durur; modelin o görünümdeki dış hattı fotoğraftaki kenara çekilir, ön görünümde burun
izdüşümü sabit tutulur (yalnız derinlik değişir). Test 5.12: siluet hatası ~20 → ~12 px,
profil fotoğrafıyla karşılaştırmada burun ucu çıkıklığı gerçeğe yaklaştı.

DENENİP BIRAKILAN = refine_landmarks(): aşağıdaki adımlar. Noktalara iyi uyuyor ama MediaPipe'ın
çapraz burun noktaları yanıltıcı; profil fotoğrafına göre burun ucu sarkıyor.
  1. MediaPipe'ın burun noktaları (FACE_LANDMARKS_NOSE dışbükey zarfının içindeki noktalar,
     ön fotoğrafta geometrik olarak seçilir) ön kameradan ışın atılarak oturtulmuş yüzeye
     bağlanır → kişiye özel burun eşlemesi (FLAME maskeleri / resmi embedding kullanılmaz).
  2. Burun bölgesindeki köşelere (burun merkezinden ~40 mm, göz küreleri hariç) serbest offset
     verilir; bu noktalar TÜM görünümlerde (ön + çaprazlar) MediaPipe konumlarına izdüşürülür.
     Çapraz görünümler burun ucunun ne kadar çıktığını (derinliği) belirler.
  3. Laplacian düzgünlük + merkezden uzaklaştıkça artan ceza → bölge kenarında yumuşak geçiş.
Profil (right90/left90): MediaPipe tam profilde nokta bulamaz; kamerası core/profile.py'de yüz profil
çizgisinden bulunur, refine(profiles=...) ile verilirse burun silueti o fotoğrafların kenarına da çekilir
(burun sırtı, uç çıkıklığı ve kolumella açısı en net profilde görünür). Verilmezse davranış aynı.
TODO: video kareleri (F13).

Dönüş: {"verts": (5023, 3) m, + teşhis anahtarları}
"""
from __future__ import annotations

import numpy as np
import torch

from core.fit import project

REGION_MM = 40.0
ITERS = 300
W_LAP = 500.0
W_MAG = 2.0
GRAZE_COS = 0.4      # ön kamerada yüzey normali ile ışın arası cos alt sınırı


def _components(n_verts: int, faces: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    g = coo_matrix((np.ones(len(i)), (i, j)), shape=(n_verts, n_verts))
    _, lab = connected_components(g, directed=False)
    return lab


def nose_mp_indices(pts: np.ndarray) -> np.ndarray:
    """Ön görünümde burun zarfının içindeki MediaPipe noktaları (iris hariç)."""
    import cv2
    from mediapipe.tasks.python import vision

    conn = vision.FaceLandmarksConnections.FACE_LANDMARKS_NOSE
    base = sorted({i for c in conn for i in (c.start, c.end)})
    hull = cv2.convexHull(pts[base].astype(np.float32))
    inside = [i for i in range(468)
              if cv2.pointPolygonTest(hull, (float(pts[i, 0]), float(pts[i, 1])), True) >= -1.0]
    return np.array(sorted(set(inside) | set(base)), np.int64)


def _raycast(orig: np.ndarray, dirs: np.ndarray, tri: np.ndarray):
    """Möller–Trumbore, her ışın için en yakın üçgen: (face, bary(3)) ya da -1."""
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    s = orig - v0
    q = np.cross(s, e1)
    t_num = (e2 * q).sum(1)
    out_f = np.full(len(dirs), -1)
    out_b = np.zeros((len(dirs), 3), np.float32)
    for k, d in enumerate(dirs):
        p = np.cross(d, e2)
        det = (e1 * p).sum(1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        u = (s * p).sum(1) * inv
        v = (q @ d) * inv
        t = t_num * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        if hit.any():
            i = np.where(hit)[0][np.argmin(t[hit])]
            out_f[k] = i
            out_b[k] = (1 - u[i] - v[i], u[i], v[i])
    return out_f, out_b


def _vertex_normals_t(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=1)
    vn = torch.zeros_like(v).index_add_(0, f[:, 0], fn).index_add_(0, f[:, 1], fn).index_add_(0, f[:, 2], fn)
    return vn / (vn.norm(dim=1, keepdim=True) + 1e-12)


def refine_landmarks(verts, fitted: dict, lms: dict, inputs: dict, faces: np.ndarray | None = None,
                     device: str = "cuda") -> dict:
    """DENENDİ, KULLANILMIYOR: MediaPipe burun noktaları çaprazda yanıltıyor (uç sarkıyor)."""
    if faces is None:
        from app import config
        faces = np.load(config.FLAME_NPZ)["f"].astype(np.int64)
    verts = np.asarray(verts, np.float32)
    views = [k[4:] for k in fitted if k.startswith("cam_") and f"{k[4:]}_pts" in lms]
    if not views:
        return {"verts": verts}
    ref = min(views, key=lambda a: abs(float(lms[f"{a}_yaw"])))   # en önden görünüm

    # Kafa bileşeni (göz küreleri ayrı bileşenler)
    lab = _components(len(verts), faces)
    head_lab = np.bincount(lab).argmax()
    head_faces = faces[lab[faces[:, 0]] == head_lab]

    # 1) Burun noktalarını ön kameradan ışınla yüzeye bağla
    mp_idx = nose_mp_indices(lms[f"{ref}_pts"])
    Rt, f = fitted[f"cam_{ref}"], float(fitted[f"f_{ref}"])
    h, w = (float(x) for x in lms[f"{ref}_hw"])
    R, t = Rt[:, :3], Rt[:, 3]
    cam_c = -R.T @ t
    uv = lms[f"{ref}_pts"][mp_idx]
    d_cam = np.stack([(uv[:, 0] - w / 2) / f, -(uv[:, 1] - h / 2) / f, -np.ones(len(uv))], 1)
    d_obj = d_cam @ R
    d_obj /= np.linalg.norm(d_obj, axis=1, keepdims=True)
    fidx, bary = _raycast(cam_c, d_obj, verts[head_faces].astype(np.float64))
    keep = fidx >= 0
    # Yüzeye yalayarak çarpan ışınlar (burun altı, kanat kenarı) güvenilmez → at
    tri = verts[head_faces[np.maximum(fidx, 0)]]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    keep &= (-(fn * d_obj).sum(1)) > GRAZE_COS
    mp_idx, tri_v, bary = mp_idx[keep], head_faces[fidx[keep]], bary[keep]

    # 2) Bölge: burun noktalarının ağırlık merkezinden REGION_MM içindeki kafa köşeleri
    hits = (verts[tri_v] * bary[..., None]).sum(1)
    center = hits.mean(0)
    dist = np.linalg.norm(verts - center, axis=1)
    region = np.where((dist < REGION_MM / 1000) & (lab == head_lab))[0]
    rmap = -np.ones(len(verts), np.int64)
    rmap[region] = np.arange(len(region))

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    V = torch.as_tensor(verts, device=dev)
    F = torch.as_tensor(faces, device=dev)
    reg_t = torch.as_tensor(region, device=dev)
    tri_t = torch.as_tensor(tri_v, device=dev)
    bary_t = torch.as_tensor(bary, device=dev)
    falloff = torch.as_tensor((dist[region] * 1000 / REGION_MM) ** 4, device=dev, dtype=torch.float32)

    # Uniform Laplacian; bölge dışı komşunun offset'i 0 → kenar sabit kalır
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    e = e[rmap[e[:, 0]] >= 0]
    deg_t = torch.as_tensor(np.bincount(rmap[e[:, 0]], minlength=len(region)).astype(np.float32), device=dev)
    rows = torch.as_tensor(rmap[e[:, 0]], device=dev)
    nbr_r = torch.as_tensor(rmap[e[:, 1]], device=dev)
    nbr_in = (nbr_r >= 0)[:, None].float()
    nbr_r = nbr_r.clamp(min=0)

    cams = {}
    for ad in views:
        Rt_ = fitted[f"cam_{ad}"].astype(np.float32)
        tgt = torch.as_tensor(lms[f"{ad}_pts"][mp_idx], device=dev, dtype=torch.float32)
        span = (tgt.max(0).values - tgt.min(0).values).norm()
        hh, ww = (float(x) for x in lms[f"{ad}_hw"])
        cams[ad] = dict(R=torch.as_tensor(Rt_[:, :3], device=dev), t=torch.as_tensor(Rt_[:, 3], device=dev),
                        f=float(fitted[f"f_{ad}"]), cx=ww / 2, cy=hh / 2, tgt=tgt,
                        scale=100.0 / span, w=torch.ones(len(tgt), device=dev))

    D = torch.zeros(len(region), 3, device=dev, requires_grad=True)

    def deformed():
        return V.index_add(0, reg_t, D)

    def update_vis():
        with torch.no_grad():
            v = deformed()
            n = _vertex_normals_t(v, F)
            p = (v[tri_t] * bary_t[..., None]).sum(1)
            pn = (n[tri_t] * bary_t[..., None]).sum(1)
            for c in cams.values():
                pc = p @ c["R"].T + c["t"]
                view = -pc / pc.norm(dim=1, keepdim=True)
                c["w"] = ((((pn @ c["R"].T) * view).sum(-1) - 0.05) / 0.3).clamp(0, 1)

    def reproj(v):
        p = (v[tri_t] * bary_t[..., None]).sum(1)
        total, errs = 0.0, {}
        for ad, c in cams.items():
            uvp, _ = project(p, c["R"], c["t"], c["f"], c["cx"], c["cy"])
            d = uvp - c["tgt"]
            total = total + (c["w"] * (d * c["scale"]).pow(2).sum(-1)).sum() / c["w"].sum().clamp(min=1e-6)
            errs[ad] = float((c["w"] * d.detach().norm(dim=-1)).sum() / c["w"].sum().clamp(min=1e-6))
        return total, errs

    update_vis()
    with torch.no_grad():
        _, err_before = reproj(deformed())
    opt = torch.optim.Adam([D], lr=2e-4)
    for i in range(ITERS):
        opt.zero_grad()
        loss, _ = reproj(deformed())
        Dm = D * 1000   # mm
        nb = torch.zeros_like(Dm).index_add_(0, rows, Dm[nbr_r] * nbr_in)
        lap = Dm - nb / deg_t[:, None]
        loss = loss + W_LAP * lap.pow(2).sum(-1).mean() + W_MAG * (falloff * Dm.pow(2).sum(-1)).mean()
        loss.backward()
        opt.step()
        if i % 100 == 99:
            update_vis()

    with torch.no_grad():
        v = deformed()
        _, err_after = reproj(v)
        out = v.cpu().numpy()
    disp = np.linalg.norm(out - verts, axis=1) * 1000
    res = {"verts": out, "nose_mp_idx": mp_idx, "nose_region": region,
           "nose_max_mm": np.float32(disp.max()), "nose_mean_mm": np.float32(disp[region].mean())}
    for ad in views:
        res[f"nose_err_before_{ad}"] = np.float32(err_before[ad])
        res[f"nose_err_after_{ad}"] = np.float32(err_after[ad])
    return res


# ---------------------------------------------------------------------------
# Ana yol: çapraz fotoğraflarda burun SİLUETİ.
# ±45°'de burun ucu ve sırtı arka plana karşı durur → fotoğrafta güçlü bir kenar.
# Modelin o görünümdeki dış hattı (siluet) bu kenara çekilir; ön görünümde burun
# bölgesi köşelerinin izdüşümü sabit tutulur (yalnız derinlik serbest).
# ---------------------------------------------------------------------------
SIL_REGION_MM = 45.0
SIL_MIN_YAW = 20.0      # bundan küçük |yaw| görünümde siluet kullanılmaz
SEARCH_PX = (-25, 45)   # normal boyunca arama (− içeri, + dışarı), REF_SPAN_PX boyutundaki yüz için
FRONT_SEARCH_PX = (-10, 16)  # ön alt burun kenarı arama (yukarı − / aşağı +)
REF_SPAN_PX = 620.0     # test fotoğraflarında (1200×1600) yüz noktalarının köşegeni ~590–660 px
ROUNDS = 8
ITERS_PER_ROUND = 120
W_SIL = 1.0
W_FRONT = 0.08          # hafif ön sabitleyici (eski 1.0 değeri burun ucunun aşağı inmesini/genişlemesini kilitliyordu)
W_FRONT_LMK = 2.5       # ön fotoğraftaki MediaPipe burun noktaları (örtülme yok)
W_FRONT_EDGE = 1.5      # ön fotoğrafta burun ucu ve kanatların alt gölge sınırı
W_SIL_LAP = 300.0
W_SIL_MAG = 1.0
MAX_TIP_MM = 16.0      # güvenlik freni: burun ucu bundan fazla oynarsa şüpheli (büyük burun ucu + dikey iniş payı)
MAX_MOVE_MM = 35.0     # güvenlik freni: herhangi bir köşe bundan fazla oynarsa kesin bozulma
ON_OUTLINE_PX = 5.0   # kontur köşesi dış çizgiye bu kadar yakınsa siluet sayılır (REF_SPAN_PX ölçeğinde)
NO_GAIN_RATIO = 0.9    # güvenlik freni: siluet hatası en az %10 azalmalı
W_PROFILE = 3.0        # profil görünümünün siluet ağırlığı (çaprazlara göre)


def _edge_pairs(faces: np.ndarray):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    fid = np.tile(np.arange(len(faces)), 3)
    key = np.sort(e, 1)
    o = np.lexsort((key[:, 1], key[:, 0]))
    key, fid = key[o], fid[o]
    same = np.where((key[1:] == key[:-1]).all(1))[0]
    return key[same], fid[same], fid[same + 1]


def _project_np(p, Rt, f, w, h):
    pc = p @ Rt[:, :3].T + Rt[:, 3]
    uv = np.stack([w / 2 + f * pc[:, 0] / -pc[:, 2], h / 2 - f * pc[:, 1] / -pc[:, 2]], -1)
    return uv, pc


def _sample(img, uv):
    """En yakın komşu örnekleme (sınır dışı → 0)."""
    h, w = img.shape[:2]
    x = np.round(uv[..., 0]).astype(int)
    y = np.round(uv[..., 1]).astype(int)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = np.zeros(uv.shape[:-1], img.dtype)
    out[ok] = img[y[ok], x[ok]]
    return out


def _silhouette_targets(v, head_faces, faces, pairs, region_mask, Rt, f, w, h, gx, gy, strength_min, px=1.0,
                        search=SEARCH_PX):
    """Bu görünümde bölgedeki siluet köşeleri, 2D dış normalleri ve fotoğraftaki kenar hedefleri."""
    import cv2

    uv, pc = _project_np(v, Rt, f, w, h)
    mask = np.zeros((int(h), int(w)), np.uint8)
    cv2.fillPoly(mask, [np.round(uv[t]).astype(np.int32) for t in head_faces], 1)
    # Yalnız dış çizgi: göz boşlukları (göz küreleri ayrı parça) içte delik bırakmasın
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = cv2.drawContours(np.zeros_like(mask), cs, -1, 1, -1)
    E, F1, F2 = pairs
    tri = pc[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    facing = (n * -tri.mean(1)).sum(1) > 0
    cv_ = np.unique(E[facing[F1] != facing[F2]])
    cv_ = cv_[region_mask[cv_]]
    if len(cv_) == 0:
        return None
    boundary = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
    dt = cv2.distanceTransform((1 - boundary).astype(np.uint8), cv2.DIST_L2, 3)
    cv_ = cv_[_sample(dt, uv[cv_]) < max(2.5, ON_OUTLINE_PX * px)]   # üçgen ağında kontur köşeleri dış çizginin birkaç px içinde kalabilir
    if len(cv_) == 0:
        return None
    sm = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 4)
    mx, my = cv2.Sobel(sm, cv2.CV_32F, 1, 0), cv2.Sobel(sm, cv2.CV_32F, 0, 1)
    nrm = -np.stack([_sample(mx, uv[cv_]), _sample(my, uv[cv_])], -1)    # dışarı
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    # Arama mesafesi yüzün fotoğraftaki boyutuyla ölçeklenir (düşük çözünürlükte aynı mm)
    s = np.arange(round(search[0] * px), round(search[1] * px) + 1, dtype=np.float32)
    pts = uv[cv_, None, :] + s[None, :, None] * nrm[:, None, :]
    g = np.abs(_sample(gx, pts) * nrm[:, None, 0] + _sample(gy, pts) * nrm[:, None, 1])
    g = g * (1.0 - 0.3 * np.abs(s) / max(abs(s[0]), s[-1]))[None]   # yakına hafif öncelik
    best = g.argmax(1)
    ok = g[np.arange(len(cv_)), best] > strength_min
    tgt = uv[cv_] + s[best][:, None] * nrm
    return cv_[ok], nrm[ok].astype(np.float32), tgt[ok].astype(np.float32)


def edge_targets(v, head_faces, faces, pairs, region, c, search=SEARCH_PX, step_px=6.0):
    """Siluet KENARLARI boyunca sık örnekler (köşe değil: üçgen ağında dış çizgiye az köşe düşer).

    c: {"Rt", "f", "w", "h", "px", "gx", "gy", "smin"}. Maske dış çizgiden doldurulur (fillPoly üst üste
    binen üçgenleri birbirinden siler → delikli maske, iç çizgiler kenar sanılır).

    Dönüş: (ia, ib, t, nrm, tgt) → nokta = v[ia]·(1−t) + v[ib]·t; nrm dış 2D normal; tgt fotoğraftaki kenar.
    """
    import cv2

    Rt, f, w, h, px = c["Rt"], c["f"], c["w"], c["h"], c["px"]
    uv, pc = _project_np(v, Rt, f, w, h)
    mask = np.zeros((int(h), int(w)), np.uint8)
    cv2.fillPoly(mask, list(np.round(uv[head_faces]).astype(np.int32)), 1)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = cv2.drawContours(np.zeros_like(mask), cs, -1, 1, -1)
    E, F1, F2 = pairs
    tri = pc[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    facing = (n * -tri.mean(1)).sum(1) > 0
    ce = E[(facing[F1] != facing[F2]) & region[E[:, 0]] & region[E[:, 1]]]
    if len(ce) == 0:
        return None
    L = np.linalg.norm(uv[ce[:, 0]] - uv[ce[:, 1]], axis=1)
    k = np.maximum(1, np.ceil(L / step_px).astype(int))
    ia, ib = np.repeat(ce[:, 0], k), np.repeat(ce[:, 1], k)
    t = np.concatenate([(np.arange(m) + 0.5) / m for m in k]).astype(np.float32)
    p = uv[ia] * (1 - t[:, None]) + uv[ib] * t[:, None]
    boundary = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
    dt = cv2.distanceTransform((1 - boundary).astype(np.uint8), cv2.DIST_L2, 3)
    on = _sample(dt, p) < max(2.5, ON_OUTLINE_PX * px)
    ia, ib, t, p = ia[on], ib[on], t[on], p[on]
    if len(p) == 0:
        return None
    sm = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 4)
    mx, my = cv2.Sobel(sm, cv2.CV_32F, 1, 0), cv2.Sobel(sm, cv2.CV_32F, 0, 1)
    nrm = -np.stack([_sample(mx, p), _sample(my, p)], -1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    s = np.arange(round(search[0] * px), round(search[1] * px) + 1, dtype=np.float32)
    q = p[:, None, :] + s[None, :, None] * nrm[:, None, :]
    g = np.abs(_sample(c["gx"], q) * nrm[:, None, 0] + _sample(c["gy"], q) * nrm[:, None, 1])
    g = g * (1.0 - 0.3 * np.abs(s) / max(abs(s[0]), s[-1]))[None]
    best = g.argmax(1)
    ok = g[np.arange(len(p)), best] > c["smin"]
    tgt = p + s[best][:, None] * nrm
    return (ia[ok], ib[ok], t[ok], nrm[ok].astype(np.float32), tgt[ok].astype(np.float32))


def _edge_err(v, r, c):
    """edge_targets hedeflerine ortalama normal yönlü uzaklık (px)."""
    ia, ib, t, nrm, tgt = r
    uv, _ = _project_np(v[ia] * (1 - t[:, None]) + v[ib] * t[:, None], c["Rt"], c["f"], c["w"], c["h"])
    return float(np.abs(((tgt - uv) * nrm).sum(1)).mean())


def _front_bottom_targets(v, faces, pairs, lower_region, fc, search=FRONT_SEARCH_PX, step_px=4.0):
    """Ön görünümde burun ucu ve kanatların alt kenar konturunu fotoğraftaki koyu geçişe oturtur."""
    Rt, f, w, h, px = fc["Rt"], fc["f"], fc["w"], fc["h"], fc["px"]
    uv, pc = _project_np(v, Rt, f, w, h)
    E, F1, F2 = pairs
    tri = pc[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    facing = (n * -tri.mean(1)).sum(1) > 0
    is_ce = (facing[F1] != facing[F2]) & lower_region[E[:, 0]] & lower_region[E[:, 1]]
    if not is_ce.any():
        return None
    ce, f1, f2 = E[is_ce], F1[is_ce], F2[is_ce]
    ff = np.where(facing[f1], f1, f2)
    fv = faces[ff]
    third = np.where((fv[:, 0] != ce[:, 0]) & (fv[:, 0] != ce[:, 1]), fv[:, 0],
                     np.where((fv[:, 1] != ce[:, 0]) & (fv[:, 1] != ce[:, 1]), fv[:, 1], fv[:, 2]))
    e_dir = uv[ce[:, 1]] - uv[ce[:, 0]]
    e_unit = e_dir / (np.linalg.norm(e_dir, axis=1, keepdims=True) + 1e-9)
    out2d = 0.5 * (uv[ce[:, 0]] + uv[ce[:, 1]]) - uv[third]
    nrm_e = out2d - (out2d * e_unit).sum(1, keepdims=True) * e_unit
    nrm_e /= np.linalg.norm(nrm_e, axis=1, keepdims=True) + 1e-9
    down = nrm_e[:, 1] > 0.35          # görüntüde +y aşağı → alt burun ucu, kolumella ve kanat kenarları
    if not down.any():
        return None
    ce, nrm_e = ce[down], nrm_e[down]
    L = np.linalg.norm(uv[ce[:, 0]] - uv[ce[:, 1]], axis=1)
    k = np.maximum(1, np.ceil(L / step_px).astype(int))
    ia, ib = np.repeat(ce[:, 0], k), np.repeat(ce[:, 1], k)
    t = np.concatenate([(np.arange(m) + 0.5) / m for m in k]).astype(np.float32)
    nrm = np.repeat(nrm_e, k, axis=0).astype(np.float32)
    p = uv[ia] * (1 - t[:, None]) + uv[ib] * t[:, None]
    s = np.arange(round(search[0] * px), round(search[1] * px) + 1, dtype=np.float32)
    q = p[:, None, :] + s[None, :, None] * nrm[:, None, :]
    # Parlak burun derisinden koyu burun deliği/dudak üstü gölgesine geçiş (−grad·nrm > 0)
    g = -(_sample(fc["gx"], q) * nrm[:, None, 0] + _sample(fc["gy"], q) * nrm[:, None, 1])
    g = np.maximum(g, 0.0) * (1.0 - 0.35 * np.abs(s) / max(abs(s[0]), s[-1]))[None]
    best = g.argmax(1)
    ok = g[np.arange(len(p)), best] > fc["smin"]
    if not ok.any():
        return None
    tgt = p + s[best][:, None] * nrm
    return (ia[ok], ib[ok], t[ok], nrm[ok], tgt[ok].astype(np.float32))


def refine(verts, fitted: dict, lms: dict, inputs: dict, faces: np.ndarray | None = None,
           device: str = "cuda", profiles: dict | None = None) -> dict:
    import cv2
    from core.landmarks import load_rgb

    if faces is None:
        from app import config
        faces = np.load(config.FLAME_NPZ)["f"].astype(np.int64)
    verts = np.asarray(verts, np.float32)
    views = [k[4:] for k in fitted if k.startswith("cam_") and f"{k[4:]}_pts" in lms]
    side = [a for a in views if abs(float(lms[f"{a}_yaw"])) >= SIL_MIN_YAW and a in inputs]
    profiles = profiles or {}
    prof = [k[4:] for k in profiles if k.startswith("cam_") and k[4:] not in views]
    if not side and not prof:
        return {"verts": verts}
    front = min(views, key=lambda a: abs(float(lms[f"{a}_yaw"])))

    lab = _components(len(verts), faces)
    head_lab = np.bincount(lab).argmax()
    head_faces = faces[lab[faces[:, 0]] == head_lab]
    pairs = _edge_pairs(faces)

    head = np.where(lab == head_lab)[0]
    tip_i = head[np.argmax(verts[head, 2])]
    tip = verts[tip_i]
    center = tip + np.array([0, 0.005, -0.015], np.float32)
    dist = np.linalg.norm(verts - center, axis=1)
    region = np.where((dist < SIL_REGION_MM / 1000) & (lab == head_lab))[0]
    region_mask = np.zeros(len(verts), bool)
    region_mask[region] = True
    rmap = -np.ones(len(verts), np.int64)
    rmap[region] = np.arange(len(region))

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    V = torch.as_tensor(verts, device=dev)
    reg_t = torch.as_tensor(region, device=dev)
    falloff = torch.as_tensor((dist[region] * 1000 / SIL_REGION_MM) ** 4, device=dev, dtype=torch.float32)

    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    e = e[rmap[e[:, 0]] >= 0]
    deg_t = torch.as_tensor(np.bincount(rmap[e[:, 0]], minlength=len(region)).astype(np.float32), device=dev)
    rows = torch.as_tensor(rmap[e[:, 0]], device=dev)
    nbr_r = torch.as_tensor(rmap[e[:, 1]], device=dev)
    nbr_in = (nbr_r >= 0)[:, None].float()
    nbr_r = nbr_r.clamp(min=0)

    def _span(ad):
        return float(np.linalg.norm(lms[f"{ad}_pts"].max(0) - lms[f"{ad}_pts"].min(0)))

    def _depth(Rt):
        return -float((Rt[:, :3] @ tip + Rt[:, 3])[2])

    # Profilde MediaPipe noktası yok: yüz boyu (px) ön görünümdeki nokta köşegeninin metre karşılığından
    Rf = fitted[f"cam_{front}"].astype(np.float32)
    diag_m = _span(front) * _depth(Rf) / float(fitted[f"f_{front}"])

    def cam(ad):
        if ad in prof:
            Rt = np.asarray(profiles[f"cam_{ad}"], np.float32)
            hh, ww = (float(x) for x in profiles[f"hw_{ad}"])
            f_ = float(profiles[f"f_{ad}"])
            span = diag_m * f_ / max(_depth(Rt), 0.05)
            wv = W_PROFILE
        else:
            Rt = fitted[f"cam_{ad}"].astype(np.float32)
            hh, ww = (float(x) for x in lms[f"{ad}_hw"])
            f_ = float(fitted[f"f_{ad}"])
            span = _span(ad)
            wv = 1.0
        return dict(Rt=Rt, R=torch.as_tensor(Rt[:, :3], device=dev), t=torch.as_tensor(Rt[:, 3], device=dev),
                    f=f_, w=ww, h=hh, scale=100.0 / span, span=span, wv=wv)

    cams = {a: cam(a) for a in side + prof}
    for a in side + prof:
        c = cams[a]
        c["px"] = float(np.clip(c["span"] / REF_SPAN_PX, 0.25, 4.0))
        if a in prof:
            # Profil: fotoğraf yerine temiz siluet maskesi (saç telleri, kıyafet deseni kenar sanılmasın)
            g = cv2.resize(np.asarray(profiles[f"tmask_{a}"], np.float32), (int(c["w"]), int(c["h"])),
                           interpolation=cv2.INTER_LINEAR) * 255.0
        else:
            g = cv2.cvtColor(load_rgb(inputs[a])[0], cv2.COLOR_RGB2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), max(0.8, 2 * c["px"]))
        c["gx"], c["gy"] = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        mag = np.hypot(c["gx"], c["gy"])
        c["smin"] = float(0.3 * np.percentile(mag[mag > 1e-3], 99)) if a in prof else float(np.percentile(mag, 85))
    fc = cam(front)
    fc["px"] = float(np.clip(fc["span"] / REF_SPAN_PX, 0.25, 4.0))
    uv_front0, _ = project(V[reg_t], fc["R"], fc["t"], fc["f"], fc["w"] / 2, fc["h"] / 2)

    # Ön fotoğrafta burun bölgesi içindeki MediaPipe↔FLAME noktaları (örtülme yok → doğrudan 2B hedef)
    lmk_vidx = lmk_bary = lmk_tgt = None
    try:
        from app import config
        from core.flame import embedding as emb_mod

        emb = emb_mod.load(config.MP_EMBEDDING, faces)
        in_nose = region_mask[emb.vert_idx].all(1)
        if in_nose.any():
            vn0 = _vertex_normals_t(V, torch.as_tensor(faces, device=dev)).cpu().numpy()
            l3_0 = (verts[emb.vert_idx] * emb.bary[..., None]).sum(1)
            ln_0 = (vn0[emb.vert_idx] * emb.bary[..., None]).sum(1)
            ln_0 /= np.linalg.norm(ln_0, axis=1, keepdims=True) + 1e-12
            pc_0 = l3_0 @ fc["Rt"][:, :3].T + fc["Rt"][:, 3]
            view_0 = -pc_0 / (np.linalg.norm(pc_0, axis=1, keepdims=True) + 1e-12)
            cos_0 = ((ln_0 @ fc["Rt"][:, :3].T) * view_0).sum(1)
            keep_lmk = in_nose & (cos_0 > 0.25)
            if keep_lmk.any():
                lmk_vidx = torch.as_tensor(emb.vert_idx[keep_lmk], device=dev)
                lmk_bary = torch.as_tensor(emb.bary[keep_lmk], device=dev, dtype=torch.float32)
                lmk_tgt = torch.as_tensor(lms[f"{front}_pts"][emb.mp_idx[keep_lmk]], device=dev, dtype=torch.float32)
    except Exception:  # noqa: BLE001
        pass

    # Ön fotoğrafta burun ucu ve kanatların alt kenar gradyanı (delik/üst dudak sınırını yakalar)
    has_front_edge = front in inputs
    lower_region = region_mask & (verts[:, 1] < tip[1] + 0.006) & (verts[:, 2] > tip[2] - 0.032)
    if has_front_edge:
        gf = cv2.cvtColor(load_rgb(inputs[front])[0], cv2.COLOR_RGB2GRAY).astype(np.float32)
        gf = cv2.GaussianBlur(gf, (0, 0), max(0.8, 1.5 * fc["px"]))
        fc["gx"], fc["gy"] = cv2.Sobel(gf, cv2.CV_32F, 1, 0), cv2.Sobel(gf, cv2.CV_32F, 0, 1)
        fpts = lms[f"{front}_pts"]
        x0, y0 = np.clip(fpts.min(0).astype(int), 0, [int(fc["w"]) - 1, int(fc["h"]) - 1])
        x1, y1 = np.clip(fpts.max(0).astype(int), 1, [int(fc["w"]), int(fc["h"])])
        fmag = np.hypot(fc["gx"][y0:y1, x0:x1], fc["gy"][y0:y1, x0:x1])
        fc["smin"] = float(np.percentile(fmag, 70)) if fmag.size else 0.0

    D = torch.zeros(len(region), 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([D], lr=2e-4)
    diag = {}
    for rnd in range(ROUNDS):
        with torch.no_grad():
            vcur = V.index_add(0, reg_t, D).cpu().numpy()
        tg = {}
        for a, c in cams.items():
            r = edge_targets(vcur, head_faces, faces, pairs, region_mask, c)
            if r is not None and len(r[0]):
                tg[a] = tuple(torch.as_tensor(x, device=dev) for x in r)
                if rnd == 0:
                    diag[f"sil_before_{a}"] = np.float32(_edge_err(vcur, r, c))
        fg_t = None
        if has_front_edge:
            rf = _front_bottom_targets(vcur, faces, pairs, lower_region, fc)
            if rf is not None and len(rf[0]):
                fg_t = tuple(torch.as_tensor(x, device=dev) for x in rf)
                if rnd == 0:
                    diag["front_edge_before"] = np.float32(_edge_err(vcur, rf, fc))
        if not tg and fg_t is None and lmk_vidx is None:
            break
        for _ in range(ITERS_PER_ROUND):
            opt.zero_grad()
            v = V.index_add(0, reg_t, D)
            loss = 0.0
            for a, (ia, ib, tt, nrm, tgt) in tg.items():
                c = cams[a]
                uv, _ = project(v[ia] * (1 - tt[:, None]) + v[ib] * tt[:, None], c["R"], c["t"], c["f"],
                                c["w"] / 2, c["h"] / 2)
                loss = loss + W_SIL * c["wv"] * (((uv - tgt) * nrm).sum(-1) * c["scale"]).pow(2).mean()
            if fg_t is not None:
                ia, ib, tt, nrm, tgt = fg_t
                uv, _ = project(v[ia] * (1 - tt[:, None]) + v[ib] * tt[:, None], fc["R"], fc["t"], fc["f"],
                                fc["w"] / 2, fc["h"] / 2)
                df = ((uv - tgt) * nrm).sum(-1) * fc["scale"]
                loss = loss + W_FRONT_EDGE * torch.nn.functional.huber_loss(df, torch.zeros_like(df), delta=2.5)
            if lmk_vidx is not None:
                p_lmk = (v[lmk_vidx] * lmk_bary[..., None]).sum(1)
                uv_lmk, _ = project(p_lmk, fc["R"], fc["t"], fc["f"], fc["w"] / 2, fc["h"] / 2)
                loss = loss + W_FRONT_LMK * ((uv_lmk - lmk_tgt) * fc["scale"]).pow(2).sum(-1).mean()
            uvf, _ = project(v[reg_t], fc["R"], fc["t"], fc["f"], fc["w"] / 2, fc["h"] / 2)
            loss = loss + W_FRONT * ((uvf - uv_front0) * fc["scale"]).pow(2).sum(-1).mean()
            Dm = D * 1000
            lap = Dm - torch.zeros_like(Dm).index_add_(0, rows, Dm[nbr_r] * nbr_in) / deg_t[:, None]
            loss = loss + W_SIL_LAP * lap.pow(2).sum(-1).mean() + W_SIL_MAG * (falloff * Dm.pow(2).sum(-1)).mean()
            loss.backward()
            opt.step()

    with torch.no_grad():
        out = V.index_add(0, reg_t, D).cpu().numpy()
    for a, c in cams.items():
        r = edge_targets(out, head_faces, faces, pairs, region_mask, c)
        if r is not None and len(r[0]):
            diag[f"sil_after_{a}"] = np.float32(_edge_err(out, r, c))
    if has_front_edge:
        rf = _front_bottom_targets(out, faces, pairs, lower_region, fc)
        if rf is not None and len(rf[0]):
            diag["front_edge_after"] = np.float32(_edge_err(out, rf, fc))
    disp = np.linalg.norm(out - verts, axis=1) * 1000

    # Güvenlik freni: sonuç şüpheliyse burnu oynatma, oturtma çıktısını aynen döndür.
    before = [float(diag[k]) for k in diag if k.startswith("sil_before_")]
    after = [float(diag[k]) for k in diag if k.startswith("sil_after_")]
    fe_ok = ("front_edge_before" in diag and "front_edge_after" in diag
             and float(diag["front_edge_after"]) <= NO_GAIN_RATIO * float(diag["front_edge_before"]))
    sil_ok = bool(before and after and np.mean(after) <= NO_GAIN_RATIO * np.mean(before))
    reason = 0
    if not np.isfinite(out).all():
        reason = 1                                   # sayısal bozulma
    elif disp[tip_i] > MAX_TIP_MM or disp.max() > MAX_MOVE_MM:
        reason = 2                                   # burun aşırı oynadı (yanlış kenara yapışma)
    elif (not sil_ok and not fe_ok) or (before and after and np.mean(after) > 1.05 * np.mean(before)):
        reason = 3                                   # kenara yaklaşamadı (kenar bulunamadı / karışık arka plan)
    if reason:
        print(f"[nose_contour] güvenlik freni ({reason}): burun değiştirilmedi")
        out = verts.copy()
    return {"verts": out, "nose_region": region, "nose_max_mm": np.float32(disp.max()),
            "nose_mean_mm": np.float32(disp[region].mean()), "nose_brake": np.int8(reason), "nose_tip_mm": np.float32(disp[tip_i]),
            "nose_profiles": np.int8(len(prof)), **diag}
