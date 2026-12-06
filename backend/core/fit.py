"""Adım 2: FLAME'i üç fotoğrafa birlikte oturtma. Sahibi: A.

Başlangıç: ortalama FLAME yüzü (betas = 0), her kameranın açısı MediaPipe yaw'ından (RESEARCH §4 karar 2).
Optimize edilenler: ortak betas (shape), nötre yakın expr, fotoğraf başına kamera (R, t); f sabit (EXIF/varsayılan).
Kayıp: landmark izdüşüm hatası (core.flame.embedding) + betas/expr regularizasyonu.
Ölçek: iris çapı ~11.7 mm (config.IRIS_DIAMETER_MM) → kameraya uzaklık için yumuşak terim.
Kafa FLAME kanonik pozunda kalır (yüz +Z, yukarı +Y, metre); dönüş kameraya yazılır.

Kamera kuralı (OpenGL): p_cam = R @ p + t, kamera −Z'ye bakar,
    u = cx + f * X / (−Z),   v = cy − f * Y / (−Z)
MediaPipe yaw'ı doğrudan nesne dönüşü R_y(yaw) olarak başlangıç (kamera azimutu = −yaw).

Dönüş: {"verts": (5023, 3) m, "betas": (n,), "expr": (m,),
        "cam_<ad>": (3, 4) [R|t], "f_<ad>": () odak uzaklığı (piksel),
        "err_<ad>": () ortalama landmark hatası (piksel)}
"""
from __future__ import annotations

import math

import numpy as np
import torch

from app import config
from core.flame import embedding as emb_mod

N_BETAS = 100
N_EXPR = 20          # nötre yakın ifade (gülümseme vb. için az serbestlik)
W_BETAS = 4e-2
W_EXPR = 2e-2
W_DEPTH = 1.0
ITERS_CAM = 250
ITERS_ALL = 450
# Çene: 105'lik resmi eşlemede yok → çene boyu ortalama yüzden geliyor, kısa yüzde model çenesi %5–8 uzun
# çıkıyordu. MediaPipe çene ucu + iki yanındaki 6 nokta → FLAME köşesi (MediaPipe standart yüz modeli FLAME
# şablonuna 105 noktayla hizalanıp en yakın köşe, sonra kenarı güvenilir görünümlerde ince ayar).
# Kameralar da bunlarla bulunur; yalnız yüz çevresi adımına eklemek ön/çapraz çelişkisinde kalıyordu.
CHIN_MAP = {152: 3399, 148: 3397, 377: 3600, 176: 3393, 400: 3595, 149: 3392, 378: 3594}
USE_CHIN = True
CHIN_W = 6.0            # çene noktalarının ağırlığı (diğer noktalara göre)
NOSE_W_FRONT = 3.5      # ön/yakın-ön görünümde burun noktalarının ağırlığı (örtülme yok, burun ortalamada kalmasın)
NOSE_W_SIDE = 1.5       # çapraz görünümde burun noktalarının ağırlığı
NOSE_FRONT_YAW = 20.0   # |yaw| bunun altındaysa görünüm ön sayılır

_EMB_CACHE: dict = {}


def _embedding(flame):
    key = id(flame)
    if key not in _EMB_CACHE:
        _EMB_CACHE[key] = emb_mod.load(config.MP_EMBEDDING, flame.faces)
    return _EMB_CACHE[key]


def _rodrigues(r: torch.Tensor) -> torch.Tensor:
    theta = torch.sqrt((r * r).sum() + 1e-12)
    k = r / theta
    K = torch.zeros(3, 3, device=r.device, dtype=r.dtype)
    K[0, 1], K[0, 2] = -k[2], k[1]
    K[1, 0], K[1, 2] = k[2], -k[0]
    K[2, 0], K[2, 1] = -k[1], k[0]
    eye = torch.eye(3, device=r.device, dtype=r.dtype)
    return eye + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)


def project(p: torch.Tensor, R, t, f, cx, cy):
    pc = p @ R.T + t
    z = (-pc[:, 2]).clamp(min=1e-3)
    u = cx + f * pc[:, 0] / z
    v = cy - f * pc[:, 1] / z
    return torch.stack([u, v], -1), pc


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for i in range(3):
        np.add.at(vn, f[:, i], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def _with_chin(emb):
    """Resmi eşlemenin sonuna çene noktaları (köşe = barisentrik (1, 0, 0))."""
    k = np.array(list(CHIN_MAP.values()), np.int64)
    return emb_mod.Embedding(
        mp_idx=np.concatenate([emb.mp_idx, np.array(list(CHIN_MAP), np.int64)]),
        faces=np.concatenate([emb.faces, -np.ones(len(k), np.int64)]),
        bary=np.concatenate([emb.bary, np.tile(np.array([[1, 0, 0]], np.float32), (len(k), 1))]),
        vert_idx=np.concatenate([emb.vert_idx, np.stack([k, k, k], 1)]))


def _nose_landmark_mask(emb, n_verts: int, device) -> torch.Tensor:
    """nose_regions.json'daki burun bölgesine düşen embedding landmark'ları için bool maske."""
    import json
    from pathlib import Path

    fp = Path(__file__).with_name("nose_regions.json")
    if not fp.exists():
        return torch.zeros(len(emb.mp_idx), dtype=torch.bool, device=device)
    d = json.loads(fp.read_text(encoding="utf-8"))
    r = d["regions"]["nose_all"]
    nw = np.zeros(n_verts, np.float32)
    idx = np.asarray(r["indices"], np.int64)
    ok = idx < n_verts
    nw[idx[ok]] = np.asarray(r["weights"], np.float32)[ok]
    m = nw[emb.vert_idx].max(1) > 0.3
    return torch.as_tensor(m, dtype=torch.bool, device=device)


def fit_multiview(lms: dict, flame) -> dict:
    dev = flame.device
    emb = _embedding(flame)
    if USE_CHIN:
        emb = _with_chin(emb)
    nose_lmk_mask = _nose_landmark_mask(emb, flame.n_verts, dev)
    views = sorted({k[: -len("_pts")] for k in lms if k.endswith("_pts")})
    if not views:
        raise ValueError("Hiçbir fotoğrafta yüz bulunamadı")

    # Yalnız landmark üçgenlerinin köşeleri hesaplanır (hız)
    uniq, inv = np.unique(emb.vert_idx.reshape(-1), return_inverse=True)
    idx_t = torch.as_tensor(uniq, device=dev)
    inv_t = torch.as_tensor(inv.reshape(-1, 3), device=dev)
    bary_t = torch.as_tensor(emb.bary, device=dev)

    def lmk3d(betas, expr):
        v = flame.vertices(betas, expr, idx=idx_t)
        return (v[inv_t] * bary_t[..., None]).sum(1)

    # Landmark normalleri (görünürlük ağırlığı için, şablondan)
    vn = _vertex_normals(flame.v_template.cpu().numpy(), flame.faces)
    lmk_n = (vn[emb.vert_idx] * emb.bary[..., None]).sum(1)
    lmk_n = torch.as_tensor(lmk_n / np.linalg.norm(lmk_n, axis=1, keepdims=True), device=dev, dtype=torch.float32)

    betas = torch.zeros(N_BETAS, device=dev, requires_grad=True)
    expr = torch.zeros(N_EXPR, device=dev, requires_grad=True)

    with torch.no_grad():
        p0 = lmk3d(betas, expr)
    cams = {}
    for ad in views:
        h, w = (float(x) for x in lms[f"{ad}_hw"])
        f = float(lms[f"{ad}_f"])
        target = torch.as_tensor(lms[f"{ad}_pts"][emb.mp_idx], device=dev, dtype=torch.float32)
        iris = float(np.max(lms[f"{ad}_iris"]))          # yakın göz (çaprazda uzak göz küçülür)
        depth = f * config.IRIS_DIAMETER_MM / 1000.0 / iris
        c = target.mean(0)
        tx = (float(c[0]) - w / 2) * depth / f
        ty = -(float(c[1]) - h / 2) * depth / f
        yaw = math.radians(float(lms[f"{ad}_yaw"]))
        rot = torch.tensor([0.0, yaw if abs(yaw) > 1e-4 else 1e-4, 0.0], device=dev, requires_grad=True)
        R0 = _rodrigues(rot.detach())
        mean_rot = (p0.mean(0) @ R0.T)
        t = torch.tensor([tx - float(mean_rot[0]), ty - float(mean_rot[1]), -depth - float(mean_rot[2])],
                         device=dev, requires_grad=True)
        span = (target.max(0).values - target.min(0).values).norm()   # yüz boyutu, px
        cams[ad] = dict(rot=rot, t=t, f=f, cx=w / 2, cy=h / 2, target=target, depth=depth,
                        scale=100.0 / span, w=torch.ones(len(target), device=dev),
                        is_front=abs(float(lms[f"{ad}_yaw"])) < NOSE_FRONT_YAW)

    def loss_fn(use_shape: bool):
        p = lmk3d(betas, expr)
        total = 0.0
        for c in cams.values():
            R = _rodrigues(c["rot"])
            uv, pc = project(p, R, c["t"], c["f"], c["cx"], c["cy"])
            r2 = ((uv - c["target"]) * c["scale"]).pow(2).sum(-1)
            total = total + (c["w"] * r2).sum() / c["w"].sum()
            zc = -pc[:, 2].mean()
            total = total + W_DEPTH * ((zc - c["depth"]) / c["depth"] * 100).pow(2) * 0.01
        if use_shape:
            total = total + W_BETAS * betas.pow(2).sum() + W_EXPR * expr.pow(2).sum()
        return total

    def update_visibility():
        with torch.no_grad():
            p = lmk3d(betas, expr)
            for c in cams.values():
                R = _rodrigues(c["rot"])
                pc = p @ R.T + c["t"]
                view = -pc / pc.norm(dim=1, keepdim=True)
                cos = ((lmk_n @ R.T) * view).sum(-1)
                c["w"] = ((cos - 0.05) / 0.3).clamp(0.0, 1.0)
                if USE_CHIN:
                    c["w"][-len(CHIN_MAP):] *= CHIN_W
                if nose_lmk_mask.any():
                    c["w"][nose_lmk_mask] *= NOSE_W_FRONT if c["is_front"] else NOSE_W_SIDE

    cam_params = [c["rot"] for c in cams.values()] + [c["t"] for c in cams.values()]

    # Aşama 1: yalnız kameralar
    update_visibility()
    opt = torch.optim.Adam([{"params": [c["rot"] for c in cams.values()], "lr": 1e-2},
                            {"params": [c["t"] for c in cams.values()], "lr": 2e-3}])
    for i in range(ITERS_CAM):
        opt.zero_grad()
        loss_fn(False).backward()
        opt.step()
        if i == ITERS_CAM // 2:
            update_visibility()

    # Aşama 2: kameralar + şekil + ifade
    update_visibility()
    opt = torch.optim.Adam([{"params": [c["rot"] for c in cams.values()], "lr": 3e-3},
                            {"params": [c["t"] for c in cams.values()], "lr": 1e-3},
                            {"params": [betas, expr], "lr": 3e-2}])
    for i in range(ITERS_ALL):
        opt.zero_grad()
        loss_fn(True).backward()
        opt.step()
        if i % 150 == 149:
            update_visibility()
    del cam_params

    out: dict = {}
    with torch.no_grad():
        p = lmk3d(betas, expr)
        for ad, c in cams.items():
            R = _rodrigues(c["rot"])
            uv, _ = project(p, R, c["t"], c["f"], c["cx"], c["cy"])
            err = (uv - c["target"]).norm(dim=-1)
            out[f"cam_{ad}"] = torch.cat([R, c["t"][:, None]], 1).cpu().numpy()
            out[f"f_{ad}"] = np.float32(c["f"])
            out[f"err_{ad}"] = np.float32(((err * c["w"]).sum() / c["w"].sum()).item())
        out["verts"] = flame.vertices(betas, expr).cpu().numpy()
    out["betas"] = betas.detach().cpu().numpy()
    out["expr"] = expr.detach().cpu().numpy()
    return out
