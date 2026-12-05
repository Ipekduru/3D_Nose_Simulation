"""Adım 3c: saç hacmi. Sahibi: A.

FLAME'de saç yok; doku saçı kafatasının üstüne boyar, kafa üstte basık ve küçük görünür.
Burada kafatası (saç bölgesi) köşeleri normalleri boyunca DIŞARI itilir; modelin üst dış hattı
fotoğraftaki saç + kafa dış hattına (düz duvara karşı) oturur.

  - Ön plan maskesi: arka plan rengi (üst köşeler, Lab) dışında kalan her şey. Arka plan düz değilse
    (karışık) o görünüm kullanılmaz; hiçbir görünüm yoksa model aynen döner.
  - Hedef: model dış hattındaki saç köşeleri maskenin kenarına (işaretli uzaklık = 0); diğer saç
    köşeleri maskenin dışına taşamaz (görsel gövde kısıtı).
  - Kaydırma ≥ 0 (saç yalnız hacim ekler), yumuşak (Laplacian), yüz/kulak/boyun sabit.
  - Fren: dış hat hatası belirgin azalmazsa ya da kaydırma şüpheli büyükse model aynen döner.

Dönüş: {"verts", "hair_brake", "hair_max_mm", "hair_mean_mm", "hair_err_before_<ad>", "hair_err_after_<ad>"}
"""
from __future__ import annotations

import pickle

import numpy as np
import torch

from app import config
from core import nose_contour as nc

TARGET_MIN_Y = 0.03      # şablonda bu yükseklik (m) üstü dış hat köşeleri hedeflenir (kulak üstü ~0.026)
MOVE_MIN_Y = -0.01       # bunun üstündeki saç köşeleri oynayabilir (aradaki kuşak yumuşak geçiş)
L_REL_WEIGHT = 30.0      # parlaklık oranı farkının ağırlığı: gölge %25 → ~7.5, saç %80 → ~24 (eşik BG_DIST)
BG_DIST = 14.0           # ağırlıklı Lab: arka plandan bu kadar farklı piksel ön plan
BG_SPREAD = 6.0         # köşe yamaları bundan dağınıksa arka plan düz değil → görünüm atlanır
OUTLINE_PX = 2.5         # model dış hattına bu kadar yakın köşe "dış hat" (REF_SPAN_PX ölçeğinde)
MAX_MM = 60.0            # en fazla kaydırma; üstü = bozulma → fren (test: kıvırcık saçta ense üstü ~47 mm)
ROUNDS = 4
ITERS = 150
LR_MM = 0.5
W_LAP = 20.0             # mm² (komşu ortalamasından sapma). 5: siluete sıkı ama şakakta kanat/köşe; 20: yuvarlak
                         # (test: dış hat hatası 64–78 → 5–12 px); 60+: ense üstü fotoğraftan belirgin içeride
W_HULL = 0.1             # px²: saç köşesi fotoğraftaki dış hattın dışına taşarsa
W_MAG = 1e-3
NO_GAIN_RATIO = 0.8
VOLUME = 0.5             # bulunan saç kalınlığının ne kadarı uygulanır (1 = fotoğraftaki dış hat, kıvırcık uçlar dahil;
                         # arayüzde fazla dolgun göründü; %40/50/60/80 karşılaştırıldı, %50 seçildi → en çok ~19 mm, ort. ~4 mm)


def _hair_region(v_template: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Saç olabilecek kafa köşeleri: yüz, kulak, göz, boyun, alt sınır dışında kalan baş köşeleri."""
    masks = pickle.load(open(config.FLAME_NPZ.parent / "FLAME_masks.pkl", "rb"), encoding="latin1")
    head = lab == np.bincount(lab).argmax()
    m = head.copy()
    for k in ("face", "left_ear", "right_ear", "neck", "boundary", "left_eyeball", "right_eyeball", "eye_region"):
        m[np.asarray(masks[k])] = False
    m[np.asarray(masks["scalp"])] = True
    m &= head
    return m


def _laplacian(n: int, faces: np.ndarray):
    import scipy.sparse as sp

    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    return sp.eye(n) - sp.diags(1.0 / np.maximum(deg, 1)) @ A


def foreground(rgb: np.ndarray):
    """Düz arka plana karşı ön plan maskesi (uint8 0/1); arka plan düz değilse None."""
    import cv2

    h, w = rgb.shape[:2]
    # Parlaklık duvara ORANLA ölçülür (karanlık fotoğrafta da koyu saç ayrılsın) ve ağırlığı düşük tutulur:
    # duvardaki baş gölgesi (~%25 koyu) ön plan sayılmaz, saç (~%80 koyu) ve ten (renkli) sayılır.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ph, pw = max(4, int(h * 0.08)), max(4, int(w * 0.15))
    patches = [lab[:ph, :pw].reshape(-1, 3), lab[:ph, -pw:].reshape(-1, 3)]
    meds = [np.median(p, 0) for p in patches]

    def dist(x, m):
        dl = L_REL_WEIGHT * (x[..., 0] / max(float(m[0]), 1.0) - 1.0)
        return np.sqrt(dl ** 2 + (x[..., 1] - m[1]) ** 2 + (x[..., 2] - m[2]) ** 2)

    for p, m in zip(patches, meds):
        if np.percentile(dist(p, m), 90) > BG_SPREAD:
            return None
    if dist(meds[0][None], meds[1])[0] > BG_SPREAD:
        return None
    fg = (np.minimum(dist(lab, meds[0]), dist(lab, meds[1])) > BG_DIST).astype(np.uint8)
    k = max(3, int(round(min(h, w) / 300)) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
    # En büyük bileşen (kişi); içindeki delikleri doldur (açık renkli yüz/tişört bölgeleri)
    n, cc, st, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return None
    fg = (cc == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cnt, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(fg)
    cv2.drawContours(out, cnt, -1, 1, -1)
    return out


def _sdf(mask: np.ndarray) -> np.ndarray:
    """İşaretli uzaklık (px): maskenin dışında +, içinde −."""
    import cv2

    out = cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 5)
    inn = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    return (out - inn).astype(np.float32)


def _model_mask(uv: np.ndarray, faces: np.ndarray, h: int, w: int) -> np.ndarray:
    import cv2

    # Tek fillPoly çağrısı (hızlı); üst üste binen üçgenler tek-çift kuralıyla delik açabilir,
    # bu yüzden yalnız dış kontur alınıp içi doldurulur (nose_contour'daki düzeltmeyle aynı).
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, list(np.round(uv * 4).astype(np.int32)[faces]), 1, shift=2)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnt, -1, 1, -1)
    return out


def _bilinear_t(img: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    h, w = img.shape
    x = uv[:, 0].clamp(0, w - 1.001)
    y = uv[:, 1].clamp(0, h - 1.001)
    x0, y0 = x.floor().long(), y.floor().long()
    fx, fy = x - x0, y - y0
    a, b = img[y0, x0], img[y0, x0 + 1]
    c, d = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _outline_verts(v: np.ndarray, idx: np.ndarray, head_faces: np.ndarray, c: dict) -> np.ndarray:
    """idx içinden, modelin bu görünümdeki dış hattına yakın köşeler."""
    import cv2

    uv, _ = nc._project_np(v, c["Rt"], c["f"], c["w"], c["h"])
    mm = _model_mask(uv, head_faces, c["H"], c["W"])
    edge = mm - cv2.erode(mm, np.ones((3, 3), np.uint8))
    d = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 3)
    p = np.clip(np.round(uv[idx]).astype(int), 0, [c["W"] - 1, c["H"] - 1])
    return idx[d[p[:, 1], p[:, 0]] <= OUTLINE_PX * c["px"]]


def prepare(fitted: dict, lms: dict, inputs: dict) -> dict:
    """Görünüm başına kamera + ön plan işaretli uzaklığı (düz arka planlı görünümler)."""
    from core.landmarks import load_rgb

    cams = {}
    for a in [k[4:] for k in fitted if k.startswith("cam_")]:
        if f"{a}_pts" not in lms or a not in inputs:
            continue
        rgb = load_rgb(inputs[a])[0]
        fg = foreground(rgb)
        if fg is None:
            continue
        pts = lms[f"{a}_pts"]
        span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        H, W = rgb.shape[:2]
        cams[a] = dict(Rt=np.asarray(fitted[f"cam_{a}"], np.float32), f=float(fitted[f"f_{a}"]), w=float(W), h=float(H),
                       W=W, H=H, px=float(np.clip(span / nc.REF_SPAN_PX, 0.25, 4.0)), fg=fg, sdf=_sdf(fg))
    return cams


def refine(verts, fitted: dict, lms: dict, inputs: dict, faces: np.ndarray, v_template: np.ndarray) -> dict:
    verts0 = np.asarray(verts, np.float32)
    cams = prepare(fitted, lms, inputs)
    if not cams:
        return {"verts": verts0, "hair_brake": np.int8(1)}

    lab = nc._components(len(verts0), faces)
    head_faces = faces[lab[faces[:, 0]] == np.bincount(lab).argmax()]
    hair = _hair_region(v_template, lab)
    y = v_template[:, 1]
    move = np.nonzero(hair & (y > MOVE_MIN_Y))[0]
    tgt_idx = np.nonzero(hair & (y > TARGET_MIN_Y))[0]

    from core.fit import _vertex_normals

    vn = _vertex_normals(verts0, faces)
    L = _laplacian(len(verts0), faces).tocsr()
    # Laplacian yalnız oynayan köşelerin satırları; sabit komşular 0 kaydırmalı sayılır → kenarda yumuşak geçiş
    Lm = L[move][:, move].tocoo()
    Lt = torch.sparse_coo_tensor(np.vstack([Lm.row, Lm.col]), Lm.data.astype(np.float32), Lm.shape,
                                 check_invariants=False).coalesce()

    v0 = torch.as_tensor(verts0)
    n_m = torch.as_tensor(vn[move])
    sdf_t = {a: torch.as_tensor(c["sdf"]) for a, c in cams.items()}
    R_t = {a: torch.as_tensor(c["Rt"][:, :3]) for a, c in cams.items()}
    t_t = {a: torch.as_tensor(c["Rt"][:, 3]) for a, c in cams.items()}
    from core.fit import project

    def proj(a, p):
        c = cams[a]
        return project(p, R_t[a], t_t[a], c["f"], c["w"] / 2, c["h"] / 2)[0]

    def outline_err(v):
        out = {}
        for a, c in cams.items():
            o = _outline_verts(v, tgt_idx, head_faces, c)
            if len(o) == 0:
                continue
            uv, _ = nc._project_np(v[o], c["Rt"], c["f"], c["w"], c["h"])
            p = np.clip(np.round(uv).astype(int), 0, [c["W"] - 1, c["H"] - 1])
            out[a] = float(np.abs(c["sdf"][p[:, 1], p[:, 0]]).mean() / c["px"])
        return out

    before = outline_err(verts0)
    d = torch.zeros(len(move), requires_grad=True)          # mm, normal boyunca
    opt = torch.optim.Adam([d], lr=LR_MM)
    v_np = verts0
    for _ in range(ROUNDS):
        outl = {a: torch.as_tensor(np.searchsorted(move, np.intersect1d(_outline_verts(v_np, tgt_idx, head_faces, c), move)))
                for a, c in cams.items()}
        for _ in range(ITERS):
            dd = d.clamp(0, MAX_MM)
            p = v0[move] + n_m * (dd[:, None] / 1000)
            loss = W_LAP * (torch.sparse.mm(Lt, dd[:, None]) ** 2).mean() + W_MAG * dd.pow(2).mean()
            for a, c in cams.items():
                s = _bilinear_t(sdf_t[a], proj(a, p)) / c["px"]     # px (REF_SPAN_PX ölçeğinde), dışarı +
                if len(outl[a]):
                    loss = loss + huber(s[outl[a]]).mean()
                loss = loss + W_HULL * torch.relu(s).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v_np = verts0.copy()
            v_np[move] += vn[move] * (d.clamp(0, MAX_MM).numpy()[:, None] / 1000)

    # Hacim çarpanı: dış hat kıvırcık uçları da kapsar; tam oturtulan hacim arayüzde fazla dolgun göründü.
    # Şekil aynı kalır, yalnız kalınlık ölçeklenir.
    disp = d.detach().clamp(0, MAX_MM).numpy() * VOLUME
    v_np = verts0.copy()
    v_np[move] += vn[move] * (disp[:, None] / 1000)
    after = outline_err(v_np)
    diag = {f"hair_err_before_{a}": np.float32(e) for a, e in before.items()}
    diag.update({f"hair_err_after_{a}": np.float32(e) for a, e in after.items()})
    diag.update(hair_max_mm=np.float32(disp.max()), hair_mean_mm=np.float32(disp.mean()))
    eb, ea = np.mean(list(before.values())), np.mean(list(after.values()) or [np.inf])
    if not np.isfinite(v_np).all():
        return {"verts": verts0, "hair_brake": np.int8(2), **diag}
    if ea > eb * NO_GAIN_RATIO:
        return {"verts": verts0, "hair_brake": np.int8(3), **diag}
    if disp.max() >= MAX_MM - 0.5:
        return {"verts": verts0, "hair_brake": np.int8(4), **diag}
    return {"verts": v_np.astype(np.float32), "hair_brake": np.int8(0), **diag}


def huber(x: torch.Tensor, k: float = 3.0) -> torch.Tensor:
    a = x.abs()
    return torch.where(a < k, 0.5 * a ** 2, k * (a - 0.5 * k))
