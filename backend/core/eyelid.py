"""Adım 3c: göz kapağı. Sahibi: A.

Neden: oturtma (fit) gözü 20 ifade bileşeni ve düzenleme terimiyle açıklar; FLAME'in ortalama gözü
fotoğraftakinden açık kalıyor (test 6 Ara: ön fotoğrafta açıklık model %10.8–11.4, fotoğraf %8.7–8.8
göz arası; üst kapak ~%2 yukarıda). Doku fotoğraftan izdüşümle alındığı için yanlış yerdeki kapağa
kirpik/kapak çizgisi ve göz beyazı karışık basılıyor.

Yöntem: yalnız göz çevresi köşeleri (FLAME eye_region, göz küreleri hariç) serbest yer değiştirir.
Hedef: MediaPipe göz çevresi noktalarının (kapak kenarı, 16 nokta/göz) her fotoğraftaki yeri; ön
fotoğraf ağırlıklı. Bölge dışı sabit; Laplacian düzgünlüğü kaydırmayı kenara doğru yumuşakça sıfırlar.
Kapak göz küresinin içine giremez. Fren: ön hata belirgin düşmezse ya da kaydırma büyükse model aynen döner.

Dönüş: {"verts", "eyelid_brake", "eyelid_max_mm", "eyelid_err_before_<ad>", "eyelid_err_after_<ad>",
        "eyelid_open_photo", "eyelid_open_before", "eyelid_open_after"}
"""
from __future__ import annotations

import pickle

import numpy as np
import torch

from app import config
from core import nose_contour as nc
from core.fit import project

MP_EYE_L = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
MP_EYE_R = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
VIEW_W = {"front": 1.0}      # diğer görünümler (45°) için CROSS_W
CROSS_W = 0.5
ITERS = 150
LR = 4e-4                    # m
W_LAP = 30.0                 # düzgünlük (Laplacian, mm²)
W_MAG = 0.05                 # toplam kaydırma (mm²)
W_BALL = 1e4                 # göz küresine girme cezası (mm²)
BALL_GAP = 0.3e-3            # kapak küre yüzeyinden en az bu kadar dışarıda (m)
MAX_MM = 4.0                 # bundan büyük kaydırma şüpheli → fren
GAIN = 0.9                   # ön hata en az %10 düşmeli
OPEN_SCALE = 1.1             # hedef açıklık = MediaPipe halkası × bu: halka görünen açıklığın biraz içinde kalıyor
                             # (en çok üst kapağın dış üçte biri); 1.0'da göz dar/çekik görünüyordu (test 6 Ara)


def _widen(pts: np.ndarray) -> np.ndarray:
    """Göz halkalarını dikeyde açar: her üst/alt nokta çifti ortalarından OPEN_SCALE kadar uzaklaşır; köşeler sabit."""
    out = pts.copy()
    for R in (MP_EYE_L, MP_EYE_R):
        for i in range(1, 8):
            u, l = R[i], R[16 - i]
            m = (pts[u] + pts[l]) / 2
            out[u] = m + (pts[u] - m) * OPEN_SCALE
            out[l] = m + (pts[l] - m) * OPEN_SCALE
    return out


def _views(fitted, lms):
    out = []
    for k in fitted:
        if not k.startswith("cam_"):
            continue
        a = k[4:]
        if f"{a}_pts" in lms and not lms.get(f"{a}_profile", 0):
            out.append(a)
    return out


def refine(verts: np.ndarray, faces: np.ndarray, fitted: dict, lms: dict, emb, device: str = "cuda") -> dict:
    verts = np.asarray(verts, np.float32)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    masks = pickle.load(open(config.FLAME_NPZ.parent / "FLAME_masks.pkl", "rb"), encoding="latin1")
    balls = [np.asarray(masks["left_eyeball"]), np.asarray(masks["right_eyeball"])]
    free = np.zeros(len(verts), bool)
    free[masks["left_eye_region"]] = True
    free[masks["right_eye_region"]] = True
    for b in balls:
        free[b] = False
    R = np.where(free)[0]

    mp_idx = list(np.asarray(emb.mp_idx))
    rows = [mp_idx.index(i) for i in MP_EYE_L + MP_EYE_R if i in mp_idx]
    mps = [mp_idx[r] for r in rows]
    vi = torch.as_tensor(np.asarray(emb.vert_idx)[rows], device=dev, dtype=torch.long)
    bc = torch.as_tensor(np.asarray(emb.bary)[rows], device=dev, dtype=torch.float32)

    views = _views(fitted, lms)
    if not views or len(rows) < 8:
        return {"verts": verts, "eyelid_brake": np.int8(2)}
    cams = []
    for a in views:
        h, w = (float(x) for x in lms[f"{a}_hw"])
        pts = np.asarray(lms[f"{a}_pts"], np.float32)
        px = float(np.linalg.norm(pts.max(0) - pts.min(0))) / nc.REF_SPAN_PX    # 1 ref px kaç foto px
        Rt = np.asarray(fitted[f"cam_{a}"], np.float32)
        cams.append(dict(a=a, w=w, h=h, f=float(fitted[f"f_{a}"]), px=px, wt=VIEW_W.get(a, CROSS_W),
                         R=torch.as_tensor(Rt[:, :3], device=dev), t=torch.as_tensor(Rt[:, 3], device=dev),
                         tgt=torch.as_tensor(_widen(pts)[mps], device=dev)))

    # Laplacian (bölge dışı komşu = 0 kaydırma)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(np.concatenate([e, e[:, ::-1]]), 1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    e = e[free[e[:, 0]]]
    deg = np.bincount(e[:, 0], minlength=len(verts)).astype(np.float32)
    pos = -np.ones(len(verts), np.int64)
    pos[R] = np.arange(len(R))
    A = torch.sparse_coo_tensor(torch.as_tensor(np.stack([pos[e[:, 0]], e[:, 1]])),
                                torch.ones(len(e)), (len(R), len(verts))).to(dev).coalesce()
    degR = torch.as_tensor(deg[R], device=dev)[:, None]

    V = torch.as_tensor(verts, device=dev)
    Rt_idx = torch.as_tensor(R, device=dev)
    centers = [V[torch.as_tensor(b, device=dev)].mean(0) for b in balls]
    radii = [float((V[torch.as_tensor(b, device=dev)] - c).norm(dim=1).mean()) for b, c in zip(balls, centers)]
    D = torch.zeros(len(R), 3, device=dev, requires_grad=True)

    def full(D):
        return V.index_put((Rt_idx,), V[Rt_idx] + D)

    def errs(Vf):
        p = (Vf[vi] * bc[..., None]).sum(1)
        out = []
        for c in cams:
            uv, _ = project(p, c["R"], c["t"], c["f"], c["w"] / 2, c["h"] / 2)
            out.append((uv - c["tgt"]).norm(dim=1) / c["px"])
        return out, p

    def opening(Vf, c):
        p = (Vf[vi] * bc[..., None]).sum(1)
        uv, _ = project(p, c["R"], c["t"], c["f"], c["w"] / 2, c["h"] / 2)
        k = {m: i for i, m in enumerate(mps)}
        io = (c["tgt"][k[33]] - c["tgt"][k[263]]).norm()
        mo = ((uv[k[159]] - uv[k[145]]).norm() + (uv[k[386]] - uv[k[374]]).norm()) / 2 / io * 100
        fo = ((c["tgt"][k[159]] - c["tgt"][k[145]]).norm() + (c["tgt"][k[386]] - c["tgt"][k[374]]).norm()) / 2 / io * 100
        return float(fo), float(mo)

    with torch.no_grad():
        before, _ = errs(V)
    opt = torch.optim.Adam([D], lr=LR)
    for _ in range(ITERS):
        opt.zero_grad()
        Vf = full(D)
        es, _ = errs(Vf)
        loss = sum(c["wt"] * torch.nn.functional.huber_loss(x, torch.zeros_like(x), delta=3.0) for c, x in zip(cams, es))
        Dm = D * 1e3
        Df = torch.zeros(len(verts), 3, device=dev).index_put((Rt_idx,), Dm)
        lap = Dm - torch.sparse.mm(A, Df) / degR.clamp(min=1)
        loss = loss + W_LAP * lap.pow(2).sum(1).mean() + W_MAG * Dm.pow(2).sum(1).mean()
        q = Vf[Rt_idx]
        for c0, r0 in zip(centers, radii):
            pen = torch.relu(r0 + BALL_GAP - (q - c0).norm(dim=1)) * 1e3
            loss = loss + W_BALL * pen.pow(2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        Vf = full(D)
        after, _ = errs(Vf)
        max_mm = float(D.norm(dim=1).max() * 1e3)
    diag = {"eyelid_max_mm": np.float32(max_mm)}
    for c, b, a in zip(cams, before, after):
        diag[f"eyelid_err_before_{c['a']}"] = np.float32(float(b.mean()))
        diag[f"eyelid_err_after_{c['a']}"] = np.float32(float(a.mean()))
    fc = next((c for c in cams if c["a"] == "front"), cams[0])
    fo, mo0 = opening(V, fc)
    _, mo1 = opening(Vf, fc)
    diag.update(eyelid_open_photo=np.float32(fo), eyelid_open_before=np.float32(mo0), eyelid_open_after=np.float32(mo1))
    fb, fa = diag[f"eyelid_err_before_{fc['a']}"], diag[f"eyelid_err_after_{fc['a']}"]
    if max_mm > MAX_MM or fa > GAIN * fb:
        print(f"[eyelid] fren: hata {fb:.2f}→{fa:.2f}, en büyük kaydırma {max_mm:.1f} mm")
        return {"verts": verts, "eyelid_brake": np.int8(1), **diag}
    return {"verts": Vf.cpu().numpy().astype(np.float32), "eyelid_brake": np.int8(0), **diag}
