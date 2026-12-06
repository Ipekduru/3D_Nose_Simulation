"""Burun alt bölgesi için ek MediaPipe ↔ FLAME eşlemesi → core/nose_lmk.json. Sahibi: C.

Neden: resmi eşlemede (105 nokta) burnun alt kısmından yalnız 98, 327, 2, 4 var; delik halkası, kanat dış kenarı,
burun ucu (1) ve kolumella yok. Bu yüzden delik/kolumella/kanat şekli hiçbir adımda fotoğrafa oturtulmuyor,
her kişide FLAME ortalaması kalıyordu (önden büyük oval delik; Sena, 2026-12-06).

Yöntem: iş klasörlerindeki ön fotoğrafların MediaPipe noktaları (x, y, derinlik z) 3B nokta bulutu sayılır.
Her kişide resmi eşlemenin 105 noktası ile FLAME şablonundaki karşılıkları arasında benzerlik dönüşümü
(Procrustes: dönme + ölçek + öteleme) bulunur; burun noktaları şablon uzayına taşınır. Kişiler arası ortanca
konum alınır ve FLAME kafa yüzeyindeki en yakın noktaya bağlanır (üçgen + barisentrik). Kişiye ait veri
dosyaya girmez: yalnız FLAME üçgen indeksi ve barisentrik koordinat yazılır.

Kullanım (backend/ içinden):  python -m scripts.build_nose_lmk [iş klasörlerinin üst dizini, varsayılan ../outputs]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HEAD_VERTS = 3931
TIP = 3564
MAX_SNAP_MM = 4.0      # şablon yüzeyine bundan uzak düşen nokta eşlenmez (yanlış hizalama)
MAX_TIP_MM = 35.0      # burun ucundan bundan uzak nokta burun bölgesi sayılmaz

# MediaPipe burun alt bölgesi: uç ve kolumella, iki delik halkası, kanatlar (sol / sağ ayna)
NOSE_LOWER = [
    1, 19, 94, 141, 370, 125, 354, 241, 461, 242, 462, 20, 250,
    79, 166, 239, 238, 60, 75, 240, 309, 392, 459, 458, 290, 305, 460,
    64, 294, 48, 278, 115, 344, 220, 440, 219, 439, 218, 438, 237, 457, 44, 274, 45, 275, 51, 281, 102, 331, 129, 358,
]
# Burun sırtının yan duvarları (Sena, 2026-12-06: sırt genişliği fazla; resmi eşlemede sırttan yalnız orta çizgi
# 4/5/6/168/195/197 var → önden sırt genişliği hiç oturtulmuyor, FLAME ortalaması kalıyordu)
NOSE_DORSUM = [3, 248, 196, 419, 122, 351, 197, 236, 456, 198, 420, 174, 399, 188, 412, 114, 343, 217, 437, 131, 360,
               209, 429, 49, 279, 193, 417]
MAX_TIP_DORSUM_MM = 50.0   # sırt noktaları uçtan daha uzakta (kök ~40 mm)


def _similarity(src, dst):
    """dst ≈ s·R·src + t (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    return s, R, md - s * R @ ms


def build(root: Path) -> dict:
    import open3d as o3d

    from app import config
    from core.flame import embedding as emb_mod

    z = np.load(config.FLAME_NPZ)
    V, F = z["v_template"].astype(np.float64), z["f"].astype(np.int64)
    emb = emb_mod.load(config.MP_EMBEDDING, F)
    dst = (V[emb.vert_idx] * emb.bary[..., None]).sum(1)
    seen, moved = set(), []
    for p in sorted(root.glob("*/landmarks.npz")):
        L = np.load(p)
        if "front_z" not in L.files:
            continue
        key = hashlib.md5(L["front_pts"].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        P = np.stack([L["front_pts"][:, 0], -L["front_pts"][:, 1], -L["front_z"]], 1).astype(np.float64)
        s, R, t = _similarity(P[emb.mp_idx], dst)
        res = np.linalg.norm((s * P[emb.mp_idx] @ R.T + t) - dst, axis=1)
        if np.median(res) > 0.004:                     # hizalama kötü (profil/eğik fotoğraf yanlış yuvada)
            continue
        moved.append(s * P[NOSE_LOWER + NOSE_DORSUM] @ R.T + t)
    if not moved:
        raise SystemExit("ön fotoğraf noktası bulunamadı")
    M = np.median(np.stack(moved), 0)
    head = F[(F < HEAD_VERTS).all(1)]
    head_ids = np.where((F < HEAD_VERTS).all(1))[0]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(head.astype(np.uint32)))
    q = scene.compute_closest_points(o3d.core.Tensor(M.astype(np.float32)))
    cp = q["points"].numpy()
    prim = q["primitive_ids"].numpy().astype(np.int64)
    uv = q["primitive_uvs"].numpy()
    out = {"mp_idx": [], "faces": [], "bary": []}
    for i, mp in enumerate(NOSE_LOWER + NOSE_DORSUM):
        d_snap = np.linalg.norm(cp[i] - M[i]) * 1000
        d_tip = np.linalg.norm(cp[i] - V[TIP]) * 1000
        lim = MAX_TIP_MM if mp in NOSE_LOWER else MAX_TIP_DORSUM_MM
        if d_snap > MAX_SNAP_MM or d_tip > lim or mp in set(int(x) for x in emb.mp_idx):
            print(f"  {mp}: atlandı (yüzeye {d_snap:.1f} mm, uca {d_tip:.0f} mm)")
            continue
        u, v = float(uv[i, 0]), float(uv[i, 1])
        out["mp_idx"].append(mp)
        out["faces"].append(int(head_ids[prim[i]]))
        out["bary"].append([round(1 - u - v, 5), round(u, 5), round(v, 5)])
    out["n_subjects"] = len(moved)
    return out


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "outputs"
    out = build(root)
    path = Path(__file__).resolve().parents[1] / "core" / "nose_lmk.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"core/nose_lmk.json: {len(out['mp_idx'])} nokta, {out['n_subjects']} kişiden")


if __name__ == "__main__":
    main()
