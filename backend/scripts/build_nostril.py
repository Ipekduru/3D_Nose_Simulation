"""Burun deliği iç yüzeyini FLAME şablonundan GEOMETRİYLE bulur → core/nostril.json. Sahibi: C.

Neden: deliklerin içi aşağı/içe bakar, ön fotoğraf onu neredeyse görmez; doku orayı ten rengiyle doldurup
delikleri açık renkli üçgenler gibi gösteriyordu. core/texture.py bu bölgeyi koyulaştırır.

Yöntem: burun bölgesinde (nose_all > 0,2) uç yüksekliğinin altındaki her kafa köşesinden, normal yönündeki
yarım küreye K ışın atılır; DIST_M içinde yine kafaya çarpanların oranı = kapalılık (0–1). Delik içi ~0,8–1,
delik ağzı ~0,4–0,6, kanat kıvrımı ve yanak < 0,35. Kapalılığı MIN_OCC üstündeki köşeler (geçiş için ağız
dahil) yazılır. Topoloji sabit olduğu için indeksler her kişide aynıdır.

Kullanım (backend/ içinden):  python -m scripts.build_nostril
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

K = 128
DIST_M = 0.03
MIN_OCC = 0.3
HEAD_VERTS = 3931
TIP = 3564


def build(v_template: np.ndarray, faces: np.ndarray, nose_all: dict) -> dict:
    import open3d as o3d

    V = np.asarray(v_template, np.float64)
    head = faces[(faces < HEAD_VERTS).all(1)]
    fn = np.cross(V[head[:, 1]] - V[head[:, 0]], V[head[:, 2]] - V[head[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, head[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    w = np.zeros(len(V))
    w[np.asarray(nose_all["indices"])] = nose_all["weights"]
    cand = np.where((w > 0.2) & (V[:, 1] < V[TIP, 1] + 0.005) & (np.arange(len(V)) < HEAD_VERTS))[0]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(head.astype(np.uint32)))
    dirs = np.random.default_rng(0).normal(size=(K, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    occ = np.zeros(len(cand))
    for i, vi in enumerate(cand):
        d = dirs * np.sign(dirs @ vn[vi])[:, None]
        rays = np.concatenate([np.repeat(V[vi][None] + vn[vi] * 1e-4, K, 0), d], 1).astype(np.float32)
        t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        occ[i] = (t < DIST_M).mean()
    keep = occ > MIN_OCC
    return {"indices": cand[keep].tolist(), "occlusion": np.round(occ[keep], 3).tolist()}


def main() -> None:
    from app import config

    z = np.load(config.FLAME_NPZ)
    here = Path(__file__).resolve().parents[1] / "core"
    nose_all = json.loads((here / "nose_regions.json").read_text(encoding="utf-8"))["regions"]["nose_all"]
    out = build(z["v_template"], z["f"], nose_all)
    (here / "nostril.json").write_text(json.dumps(out), encoding="utf-8")
    occ = np.asarray(out["occlusion"])
    print(f"core/nostril.json: {len(occ)} köşe, kapalılık > 0,6: {(occ > 0.6).sum()}")


if __name__ == "__main__":
    main()
