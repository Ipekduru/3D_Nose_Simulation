"""Burun bölgelerini FLAME şablonundan GEOMETRİYLE üretir → core/nose_regions.json. Sahibi: C.

FLAME topolojisi sabit olduğu için bölgeler ortalama kafada bir kez seçilir; indeksler her kişide
aynıdır. Ticari olmayan FLAME_masks.pkl KULLANILMAZ (README lisans tablosu).

Kullanım (backend/ içinden):
    python -m scripts.build_regions                         # assets/flame/flame2023_open.npz
    python -m scripts.build_regions --template <npz> --preview ../outputs/regions_preview
    python -m scripts.build_regions --glb ../outputs/template   # arayüz için gri şablon GLB + regions.json

Yöntem (tüm ölçüler mm, şablon koordinatı: +Y yukarı, +Z yüzün baktığı yön):
  1. Göz küreleri ayrı mesh parçası → dışlanır.
  2. Dayanak noktaları: uç = en öndeki köşe; radix = orta çizgide göz küresi merkezi yüksekliği;
     subnasale = uçtan aşağı inerken profilin kolumelladan dudağa döndüğü ilk nokta (|dz/dy| < 1).
  3. Çekirdek burun: radix ile subnasale arası, orta çizgiye uzaklık < yarı genişlik(y), yanağa göre
     öne çıkıklık > CORE_PROTRUSION; uca bağlı tek parça.
  4. nose_all: çekirdek + çevresinde FALLOFF mm yumuşak geçiş (mesh üzerinde uzaklık). Kenarda ağırlık 0
     → araçlar yüzeyi yırtmaz.
  5. Alt bölgeler (dorsum, dorsum_sides, tip, alar_base): çekirdek ağırlığıyla çarpılır; dayanak köşesinde 1.
  6. Ek araç bölgeleri (F14): radix, length, columella, alar_rim, supratip, deviation (+ nose_midline listesi).
     radix bölgesi alına doğru çekirdeğin dışına taşar; nose_all bu yüzden çekirdek ∪ radix'tir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from core.regions import REGIONS_JSON, smoothstep

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATE = ROOT / "assets" / "flame" / "flame2023_open.npz"

# --- Ayarlar (mm) ---
MIDLINE_X = 1.5            # orta çizgi köşeleri |x| < bu
CHEEK_X = 25.0             # yanak derinliğinin ölçüldüğü yan uzaklık
CORE_PROTRUSION = 3.0      # yanağa göre en az bu kadar öne çıkan köşe burundur
HALF_WIDTH_RADIX = 7.0     # kökte burnun yarı genişliği
HALF_WIDTH_BASE = 20.0     # uç seviyesinde ve altında yarı genişlik
FALLOFF = 6.0              # çekirdeğin dışındaki yumuşak geçiş
HUMP_AT = 0.4              # kemer noktası: radix→uç yolunun %40'ı
DORSUM_CORE_X, DORSUM_EDGE_X = 4.0, 9.0
DORSUM_SIDE_X = 6.0        # sırt genişliği dayanakları ±6 mm
TIP_CORE_R, TIP_EDGE_R = 8.5, 15.0   # çekirdek ±6 mm uç genişliği dayanaklarını kapsar
TIP_SIDE_X = 6.0           # uç genişliği dayanakları ±6 mm
ALAR_INNER_X = 6.0         # kanat tabanı bölgesi orta çizgiden bu kadar uzakta başlar
# Ek araçlar (F14)
RADIX_CORE_R, RADIX_EDGE_R = 4.0, 13.0      # kökten mesh üzerinde uzaklık; göz kapağına ulaşmaz
SUPRATIP_ABOVE = 7.0                         # uç üstü noktası: uçtan bu kadar yukarıda, orta çizgide
SUPRATIP_CORE_R, SUPRATIP_EDGE_R = 2.5, 8.0  # uç (8,3 mm) ve kemer etkilenmez
COLUMELLA_AT = 0.35                          # kolumella noktası: subnasale→uç arasının %35'i
COLUMELLA_CORE_R, COLUMELLA_EDGE_R = 2.0, 7.0
COLUMELLA_CORE_X, COLUMELLA_EDGE_X = 2.5, 5.5  # burun deliklerinin iç duvarı yumuşak geçişte
FLARE_DEPTH = 7.0          # kanat açıklığı noktası kanat tabanından en az bu kadar önde (z)
FLARE_CORE_Y, FLARE_EDGE_Y = 3.0, 9.0
LENGTH_KEEP_X = (8.0, 15.0)  # uzunluk: uç altında bu yanal aralıkta kanat tabanına doğru sabitlenir
GLABELLA_ABOVE = 20.0      # yüz orta çizgisi: kökün 20 mm üstü (alın) ve subnasale altında burun
                           # bölgesinin bittiği ilk orta çizgi noktası (üst dudak); ikisi de nose_all dışında


def load_template(path: Path):
    d = np.load(path)
    return d["v_template"] * 1000.0, d["f"].astype(np.int64)


def mesh_graph(v, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    n = len(v)
    return coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()


def front_midline(v, head):
    """Orta çizgideki ön yüzey profili: her 1 mm'lik y diliminde en öndeki köşe, yukarıdan aşağı."""
    idx = np.where(head & (np.abs(v[:, 0]) < MIDLINE_X) & (v[:, 2] > 0))[0]
    best = {}
    for i in idx:
        b = int(np.floor(v[i, 1]))
        if b not in best or v[i, 2] > v[best[b], 2]:
            best[b] = i
    return np.array([best[b] for b in sorted(best, reverse=True)])


def nearest(v, cand, target):
    cand = np.asarray(cand)
    return int(cand[np.argmin(np.linalg.norm(v[cand] - np.asarray(target), axis=1))])


def front_vertex_near(v, head, x, y, tol=2.5):
    """Ön yüzeyde (x, y)'ye en yakın köşe. Önce o yükseklikteki ön yüzey köşeleri seçilir
    (en öndekinden en fazla 8 mm geride), sonra x'e en yakını alınır → sol/sağ simetrik kalır."""
    c = np.where(head & (np.abs(v[:, 1] - y) < tol) & (np.abs(v[:, 0] - x) < 4.0))[0]
    c = c[v[c, 2] > v[c, 2].max() - 8.0]
    return int(c[np.argmin(np.abs(v[c, 0] - x) + 0.5 * np.abs(v[c, 1] - y))])


def build(v, f) -> dict:
    n = len(v)
    G = mesh_graph(v, f)
    _, lab = connected_components(G, directed=False)
    head = lab == np.bincount(lab).argmax()
    eyes = ~head

    # 2) Dayanak noktaları
    tip = int(np.where(head)[0][np.argmax(v[head, 2])])
    mid = front_midline(v, head)
    eye_y = v[eyes, 1].mean()
    radix = nearest(v, mid, [0, eye_y, v[mid, 2][np.argmin(np.abs(v[mid, 1] - eye_y))]])
    below = mid[v[mid, 1] < v[tip, 1] - 5]
    subnasale = int(below[-1])
    for a, b in zip(below[:-1], below[1:]):
        if abs(v[a, 2] - v[b, 2]) / max(abs(v[a, 1] - v[b, 1]), 1e-6) < 1.0:
            subnasale = int(a)
            break
    y_tip, y_rad, y_sub = v[tip, 1], v[radix, 1], v[subnasale, 1]

    # 3) Çekirdek burun
    cheek = head & (np.abs(np.abs(v[:, 0]) - CHEEK_X) < 2) & (v[:, 2] > 0)
    order = np.argsort(v[cheek, 1])
    z_cheek = np.interp(v[:, 1], v[cheek, 1][order], v[cheek, 2][order])
    t = np.clip((y_rad - v[:, 1]) / (y_rad - y_tip), 0, 1)
    half_w = HALF_WIDTH_RADIX + t * (HALF_WIDTH_BASE - HALF_WIDTH_RADIX)
    core = (head & (v[:, 1] <= y_rad + 2) & (v[:, 1] >= y_sub - 2)
            & (np.abs(v[:, 0]) < half_w) & (v[:, 2] - z_cheek > CORE_PROTRUSION))
    sub = G[core][:, core]
    _, clab = connected_components(sub, directed=False)
    core_idx = np.where(core)[0]
    core_idx = core_idx[clab == clab[np.searchsorted(core_idx, tip)]]
    core = np.zeros(n, bool)
    core[core_idx] = True

    # 4) Çekirdek ağırlığı: çekirdek + yumuşak geçiş (nose_all = bu ∪ radix, adım 6)
    d_out = dijkstra(G, indices=core_idx, min_only=True, limit=FALLOFF)
    w_all = np.where(core, 1.0, 1.0 - smoothstep(0.0, FALLOFF, d_out))
    w_all[~np.isfinite(d_out) | eyes] = 0.0

    # 5) Alt bölgeler
    y_hump = y_rad - HUMP_AT * (y_rad - y_tip)
    ax = np.abs(v[:, 0])
    rising = smoothstep(y_rad, y_hump, v[:, 1])                 # radix'te 0 → kemerde 1
    falling = 1.0 - smoothstep(y_hump, y_tip + 4.0, v[:, 1])    # kemerde 1 → uç üstünde 0
    long_hump = np.where(v[:, 1] >= y_hump, rising, falling)
    w_dorsum = w_all * long_hump * (1.0 - smoothstep(DORSUM_CORE_X, DORSUM_EDGE_X, ax))

    long_band = smoothstep(y_rad + 2, y_rad - 4, v[:, 1]) * (1.0 - smoothstep(y_tip + 10, y_tip + 4, v[:, 1]))
    w_sides = w_all * long_band * (1.0 - smoothstep(DORSUM_SIDE_X + 2, DORSUM_SIDE_X + 7, ax))

    r_tip = np.linalg.norm(v - v[tip], axis=1)
    w_tip = w_all * (1.0 - smoothstep(TIP_CORE_R, TIP_EDGE_R, r_tip))

    low = core & (v[:, 1] < y_tip)
    alar_r = int(np.where(low & (v[:, 0] < 0))[0][np.argmin(v[low & (v[:, 0] < 0), 0])])
    alar_l = int(np.where(low & (v[:, 0] > 0))[0][np.argmax(v[low & (v[:, 0] > 0), 0])])
    y_ab = 0.5 * (v[alar_l, 1] + v[alar_r, 1])
    vert = np.where(v[:, 1] >= y_ab,
                    1.0 - smoothstep(y_ab + 4, y_ab + 14, v[:, 1]),
                    1.0 - smoothstep(y_ab - 4, y_sub - 4, v[:, 1]))
    w_alar = w_all * vert * smoothstep(ALAR_INNER_X, ALAR_INNER_X + 5.0, ax)  # uç ve kolumella hareket etmez

    # 6) Ek araçlar (F14)
    # Kök: kendi ağırlığı, çekirdekle çarpılmaz (alına doğru yumuşak biter)
    d_rad = dijkstra(G, indices=radix, limit=RADIX_EDGE_R + 1)
    w_radix = 1.0 - smoothstep(RADIX_CORE_R, RADIX_EDGE_R, d_rad)
    w_radix[~np.isfinite(d_rad) | eyes] = 0.0
    w_nose = np.maximum(w_all, w_radix)

    # Uzunluk: kök sabit, uç kök→uç doğrultusunda; sırt aradan doğrusal uzar.
    # Ucun altında subnasale ve kanat tabanı sabit kalır (derinlik ve yan uzaklıkla sönümlenir).
    u = v[tip] - v[radix]
    L = np.linalg.norm(u)
    s_len = np.clip((v - v[radix]) @ u / L**2, 0.0, 1.0)
    z_sub, z_tip = v[subnasale, 2], v[tip, 2]
    below = smoothstep(y_tip + 2.0, y_tip - 4.0, v[:, 1])
    front = smoothstep(z_sub + 1.0, z_tip - 4.0, v[:, 2]) * (1.0 - smoothstep(*LENGTH_KEEP_X, ax))
    w_length = w_all * s_len * (1.0 - below * (1.0 - front))

    # Uç üstü çukurluğu: uçun hemen üstünde orta çizgi
    supratip = front_vertex_near(v, head, 0.0, y_tip + SUPRATIP_ABOVE)
    r_sup = np.linalg.norm(v - v[supratip], axis=1)
    w_supratip = w_all * (1.0 - smoothstep(SUPRATIP_CORE_R, SUPRATIP_EDGE_R, r_sup))

    # Kolumella: uçun altında orta çizgi, burun delikleri arası
    y_col = y_sub + COLUMELLA_AT * (y_tip - y_sub)
    mid_low = mid[(v[mid, 1] < y_tip - 2) & (v[mid, 1] > y_sub + 1)]
    columella = nearest(v, mid_low, [0, y_col, v[mid_low, 2][np.argmin(np.abs(v[mid_low, 1] - y_col))]])
    r_col = np.linalg.norm(v - v[columella], axis=1)
    w_columella = (w_all * (1.0 - smoothstep(COLUMELLA_CORE_R, COLUMELLA_EDGE_R, r_col))
                   * (1.0 - smoothstep(COLUMELLA_CORE_X, COLUMELLA_EDGE_X, ax)))

    # Kanat açıklığı: kanadın dışa en çok taşan yeri (taban noktasının önünde); taban sabit
    z_ab = 0.5 * (v[alar_l, 2] + v[alar_r, 2])
    lobe = core & (v[:, 1] < y_tip - 2) & (v[:, 1] > y_sub) & (v[:, 2] > z_ab + FLARE_DEPTH)
    flare_l = int(np.where(lobe & (v[:, 0] > 0))[0][np.argmax(v[lobe & (v[:, 0] > 0), 0])])
    flare_r = nearest(v, np.where(lobe & (v[:, 0] < 0))[0], v[flare_l] * [-1, 1, 1])  # aynadaki karşılığı
    y_fl = 0.5 * (v[flare_l, 1] + v[flare_r, 1])
    z_fl = 0.5 * (v[flare_l, 2] + v[flare_r, 2])
    w_flare = (w_all * smoothstep(ALAR_INNER_X, ALAR_INNER_X + 5.0, ax)
               * (1.0 - smoothstep(FLARE_CORE_Y, FLARE_EDGE_Y, np.abs(v[:, 1] - y_fl)))
               * smoothstep(z_ab + 1.5, z_fl - 1.5, v[:, 2]))

    # Eğrilik: burun orta çizgisi (şablonda x≈0 olan köşeler) + yüz orta çizgisi için burun dışı iki nokta
    nose_mid = mid[(v[mid, 1] <= y_rad) & (v[mid, 1] >= y_sub)]
    glabella = nearest(v, mid, [0, y_rad + GLABELLA_ABOVE, v[radix, 2]])
    lip = mid[(v[mid, 1] < y_sub) & (w_nose[mid] == 0)]
    philtrum = int(lip[0])
    assert w_nose[glabella] == 0 and w_nose[philtrum] == 0, "yüz orta çizgisi noktaları burun bölgesinde"

    hump = front_vertex_near(v, head, 0.0, y_hump)
    anchors = {
        "tip": tip, "radix": radix, "subnasale": subnasale, "dorsum_hump": hump,
        "dorsum_l": front_vertex_near(v, head, DORSUM_SIDE_X, y_hump),
        "dorsum_r": front_vertex_near(v, head, -DORSUM_SIDE_X, y_hump),
        "tip_l": front_vertex_near(v, head, TIP_SIDE_X, y_tip),
        "tip_r": front_vertex_near(v, head, -TIP_SIDE_X, y_tip),
        "alar_l": alar_l, "alar_r": alar_r,
        "supratip": supratip, "columella": columella, "flare_l": flare_l, "flare_r": flare_r,
        "glabella": glabella, "philtrum": philtrum,
    }

    def pack(w):
        idx = np.nonzero(w > 1e-3)[0]
        return {"indices": idx.tolist(), "weights": np.round(w[idx], 4).tolist()}

    regions = {"nose_all": pack(w_nose), "dorsum": pack(w_dorsum), "dorsum_sides": pack(w_sides),
               "tip": pack(w_tip), "alar_base": pack(w_alar),
               "radix": pack(w_radix), "length": pack(w_length), "supratip": pack(w_supratip),
               "columella": pack(w_columella), "alar_rim": pack(w_flare), "deviation": pack(w_all),
               "nose_midline": {"indices": nose_mid.tolist(), "weights": [1.0] * len(nose_mid)}}
    return {
        "source": "FLAME 2023 Open v_template, scripts/build_regions.py (geometrik seçim)",
        "anchors": {k: int(i) for k, i in anchors.items()},
        "regions": regions,
        "_debug_mm": {k: np.round(v[i], 1).tolist() for k, i in anchors.items()},
    }


def preview(v, f, data, out_dir: Path) -> None:
    """Her bölge için ön / profil / alt görünüm: gölgeli yüzey, ağırlık renkli, dayanaklar camgöbeği."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    out_dir.mkdir(parents=True, exist_ok=True)
    names = [k for k in data["regions"] if k != "nose_midline"]
    tip = v[data["anchors"]["tip"]]
    keep = np.linalg.norm(v[f].mean(1) - tip, axis=1) < 55
    faces = f[keep]
    # (yatay eksen, dikey eksen, bakış yönü): kamera bakış yönünün tersinde durur
    views = [("Ön", np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])),
             ("Profil (+X tarafı)", np.array([0, 0, -1]), np.array([0, 1, 0]), np.array([1, 0, 0])),
             ("Alt", np.array([1, 0, 0]), np.array([0, 0, 1]), np.array([0, -1, 0]))]
    cmap = plt.get_cmap("magma")
    fig, axes = plt.subplots(len(names), 3, figsize=(11, 3.6 * len(names)))
    for r, name in enumerate(names):
        w = np.zeros(len(v))
        reg = data["regions"][name]
        w[reg["indices"]] = reg["weights"]
        for c, (title, ux, uy, d) in enumerate(views):
            ax = axes[r, c]
            tri = v[faces]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            facing = n @ d > 0
            order = np.argsort(tri[facing].mean(1) @ d)
            t, nn = tri[facing][order], n[facing][order]
            shade = np.clip(0.35 + 0.65 * (nn @ d), 0, 1)[:, None]
            fw = w[faces[facing][order]].mean(1)
            col = np.where(fw[:, None] > 0.01, cmap(0.25 + 0.75 * fw)[:, :3], 0.8) * shade
            poly = np.stack([t @ ux, t @ uy], axis=-1)
            ax.add_collection(PolyCollection(poly, facecolors=col, edgecolors="none"))
            for k, i in data["anchors"].items():
                if (v[i] - tip) @ d > -25 and k not in ("glabella", "philtrum"):
                    ax.plot(v[i] @ ux, v[i] @ uy, "c+", ms=8, mew=1.5)
            ax.autoscale(); ax.set_aspect("equal")
            ax.set_title(f"{name} · {title}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_dir / "regions.png", dpi=110)


def export_glb(v, f, data, out_dir: Path) -> None:
    """Arayüz geliştirmesi için gri şablon: köşe sırası FLAME ile aynı (UV yok, dikiş bölünmesi yok)."""
    import trimesh
    from core import regions as R

    out_dir.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.Trimesh(v / 1000.0, f, process=False)
    mesh.visual.vertex_colors = [205, 180, 160, 255]
    mesh.export(out_dir / "model.glb", file_type="glb")
    reg = R.build(v / 1000.0, data)
    out = {"units": "m", "vertex_count": len(v),
           "anchors": {k: [float(x) for x in p] for k, p in reg["anchors"].items()},
           "regions": {k: {"indices": i.tolist(), "weights": w.tolist()} for k, (i, w) in reg["regions"].items()}}
    (out_dir / "regions.json").write_text(json.dumps(out), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    ap.add_argument("--preview", type=Path, default=None)
    ap.add_argument("--glb", type=Path, default=None)
    args = ap.parse_args()

    v, f = load_template(args.template)
    data = build(v, f)
    REGIONS_JSON.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"→ {REGIONS_JSON}")
    for k, p in data["_debug_mm"].items():
        print(f"  {k:12s} {p}")
    for k, r in data["regions"].items():
        print(f"  {k:12s} {len(r['indices'])} köşe")
    if args.preview:
        preview(v, f, data, args.preview)
        print(f"→ {args.preview / 'regions.png'}")
    if args.glb:
        export_glb(v, f, data, args.glb)
        print(f"→ {args.glb / 'model.glb'}, regions.json")


if __name__ == "__main__":
    main()
