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
  - Fotoğraf ağırlığındaki cos yumuşak (köşe) normalle: üçgen sınırında renk sıçraması olmaz.
  - Ön öncelik: ön fotoğrafın iyi gördüğü yerde (yüzün önü, burun sırtı/ucu) çaprazlar kullanılmaz.
    Üç fotoğraf birebir hizalı olmadığı için ortalama göz/kaşı iki kez basıyor, burun sırtında iki çaprazın
    birleştiği yerde çizgi bırakıyordu. Geçiş cos FRONT_LO..FRONT_HI aralığında yumuşak.
  - Göz küreleri (FLAME'de kafadan ayrı iki küre) yalnız fotoğraftaki göz açıklığının içinden renk alır
    (MediaPipe göz çevresi). Yoksa kapağın arkasındaki kısım kirpik/kapak rengi alıyor, render'da ikinci bir
    kirpik sırası ve camsı iris çıkıyordu. Küredeki geri kalan yer küre üzerinde iris/göz beyazından dolar. Ön fotoğraf varsa
    göz küresi yalnız ondan boyanır (çaprazların göz beyazı/yansıması camsı halka bırakıyordu).
  - Landmark'a göre eğme (WARP): model fotoğrafla birebir örtüşmezse (ör. kaş 18 px kayık) renk yanlış yere
    düşer. Her fotoğrafta MediaPipe noktası − modeldeki karşılığının izdüşümü farkı ölçülür, mesh üzerinde
    yumuşak bir alana yayılır (3B Gauss RBF) ve renk o kadar kaydırılarak alınır. Burun noktaları 0'a
    sabit (burun şekli konturla zaten fotoğrafa oturtuldu); noktalardan uzakta (kulak, ense) kayma 0.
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
# UV parçaları arası boşluk: görüntüleyici dokuyu küçültürken (mipmap) komşu parçanın / arka planın rengi sınıra
# karışmasın. Eski atlas boşluksuzdu (xatlas varsayılanı 0) → yüzde dikiş çizgileri ve düz kenarlı üçgenler.
UV_GAP_PX = max(4, round(4 * _PX))      # 2048'de 8 piksel
UV_CACHE = config.FLAME_UV.with_name(f"uv_yuz2x_bosluk{UV_GAP_PX}_{TEX_SIZE}.npz")
WEIGHT_POW = 4.0        # yüksek → her piksel en dik bakan fotoğraftan (daha az bulanık, dikiş daha belirgin)
MIN_COS = 0.15          # bundan yatık bakılan yüzey o fotoğraftan renk almaz
UV_PAD_PX = max(8, round(16 * _PX))  # UV adalarının kenarı dışına renk taşırma: boşlukların tamamı dolsun
FEATHER_PX = 12.0 * _PX  # görünürlük kenarından bu kadar doku pikseli içeri doğru ağırlık 0→1 (dikiş yumuşatma)
BG_DIST = 14.0          # Lab: arka plan rengine bundan yakın örnek alınmaz (model kişiden taşmış)
BG_SPREAD = 12.0        # üst köşeler bundan dağınıksa arka plan düz değil → arka plan reddi kapalı
SEEN_FULL_W = 0.05      # toplam ağırlık bunun altındaysa dolgu rengiyle karışır
DIFFUSE_ITERS = 300
NECK_W0 = 0.3           # FLAME kök ağırlığı bundan büyük = alt boyun
NECK_AB_DIST = 12.0     # alt boyunda ten renk tonundan (Lab a,b) bundan uzak örnek alınmaz
NECK_L_UP = 15.0        # alt boyunda yüz teninden bu kadar açık (Lab L) örnek alınmaz: beyaz tişört/yaka tonu tene yakın
FRONT_LO, FRONT_HI = 0.5, 0.8   # ön fotoğrafın yüzeye bakış cos'u: HI üstünde yalnız ön, LO altında normal harmanlama
EYE_ERODE_PX = 2.0      # göz açıklığı maskesi kirpik kenarından bu kadar içeride (1024 px yüz boyu için ölçeklenir)
# MediaPipe göz çevresi (kapak kenarı) sırasıyla
MP_EYE_L = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
MP_EYE_R = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
BROW_FRONT_ONLY = True  # kaş yalnız ön fotoğraftan: çaprazlarda kaş noktaları %4–7 kayık, karışınca kaş bulanık/soluk
BROW_FRONT_COS = (0.55, 0.8)  # ön fotoğrafın kaşa bakış cos'u: üstü tek başına ön, altı normal harmanlama
BROW_MARGIN_MM = (3.0, 7.0)   # kaş bandının (üst–alt kenar ortası) dışına bu kadar mm: tam → 0'a iner
BROW_SHARPEN = 0.45     # kaş bölgesinde dokuya keskinleştirme miktarı (unsharp mask)
BROW_SHARPEN_SIGMA = 1.2  # px (1024 doku için; ölçeklenir)
# MediaPipe kaş üst ve alt kenarı (aynı sırada eşli)
MP_BROW_UP = [[70, 63, 105, 66, 107], [300, 293, 334, 296, 336]]
MP_BROW_LO = [[46, 53, 52, 65, 55], [276, 283, 282, 295, 285]]
WARP = True             # landmark'a göre eğme (lms verilmezse kendiliğinden kapalı)
WARP_SIGMA_MM = 15.0    # kaymanın yüzeyde yayılma genişliği (noktalar ~5–10 mm aralıklı)
WARP_REG = 0.1          # RBF düzenlileştirme: tek hatalı noktayı komşularıyla yumuşatır
WARP_MIN_COS = 0.35     # kameraya bundan yatık bakan noktanın ölçümü kullanılmaz (çapraz fotoğrafta uzak yanak)
WARP_MAX_FRAC = 0.04    # kayma üst sınırı: yüz noktalarının fotoğraftaki genişliğinin bu kadarı (~1000 px yüzde 40 px)
WARP_NOSE_W = 0.5       # nose_all ağırlığı bundan büyük köşeye düşen nokta burun sayılır (kayma 0)


def bake(verts, faces, fitted: dict, inputs: dict, lms: dict | None = None) -> dict:
    """Tüm fotoğraflardan doku. lms (landmarks.detect_all) verilirse renk landmark'lara göre eğilir."""
    return _bake(verts, faces, fitted, inputs, views=None, lms=lms)


def bake_front_only(verts, faces, fitted: dict, inputs: dict, lms: dict | None = None) -> dict:
    """Güvenli mod: yalnız ön fotoğraftan izdüşüm, eğme yok. bake() çökerse pipeline bunu çağırır."""
    return _bake(verts, faces, fitted, inputs, views=["front"], lms=None)


# Burun deliği (core/nostril.json, scripts/build_nostril.py): delik içi ön fotoğrafta görünmez, ten rengiyle
# dolunca delikler açık renkli üçgen gibi duruyordu; fotoğraftaki koyu delik ise model burun tabanı biraz
# yukarıda kaldığında deliğin ALTINA (kolumella/dudak üstü) basılıyordu → iki kat delik / halka.
NOSTRIL = True
NOSTRIL_LO, NOSTRIL_HI = 0.4, 0.8   # köşe kapalılığı: LO altında ten, HI üstünde tam delik rengi (arada geçiş)
NOSTRIL_ZONE_MM = 10.0              # delik çevresi: bu uzaklıktaki deliğin dışı koyu delik gölgesi almaz
NOSTRIL_DARK_L = 35.0               # Lab L: burun teninden bu kadar koyu örnek = fotoğraftaki delik gölgesi
NOSTRIL_DEEP = 0.45                 # en derinde delik rengi bu oranda daha da koyulaşır
NOSE_GREY_CHROMA = 0.7              # burunda doygunluğu ten doygunluğunun bu oranından az örnek (duvar) alınmaz

_EMB = {}


def _embedding(faces):
    from core.flame import embedding as emb_mod

    if "e" not in _EMB:
        _EMB["e"] = emb_mod.load(config.MP_EMBEDDING, faces)
    return _EMB["e"]


def _nose_vertex_weight(n_verts):
    """FLAME köşe başına nose_all ağırlığı (core/nose_regions.json)."""
    import json
    from pathlib import Path

    w = np.zeros(n_verts)
    d = json.loads(Path(__file__).with_name("nose_regions.json").read_text(encoding="utf-8"))
    r = d["regions"]["nose_all"]
    idx = np.asarray(r["indices"], np.int64)
    ok = idx < n_verts
    w[idx[ok]] = np.asarray(r["weights"], np.float64)[ok]
    return w


def _nostril_weights(n_verts):
    """Köşe başına (delik içi ağırlığı 0–1, delik çevresi bölgesi bool). Dosya yoksa None."""
    import json
    from pathlib import Path

    fp = Path(__file__).with_name("nostril.json")
    if not fp.exists():
        return None
    d = json.loads(fp.read_text(encoding="utf-8"))
    idx = np.asarray(d["indices"], np.int64)
    occ = np.asarray(d["occlusion"], np.float64)
    ok = idx < n_verts
    w = np.zeros(n_verts)
    t = np.clip((occ[ok] - NOSTRIL_LO) / (NOSTRIL_HI - NOSTRIL_LO), 0, 1)
    w[idx[ok]] = t * t * (3 - 2 * t)
    return w


def _brow_vertex_weight(verts, faces) -> np.ndarray:
    """Kaş bandı ağırlığı (köşe başına 0–1): MediaPipe kaş üst/alt kenarlarının model üstündeki orta çizgisine
    uzaklıkla; bant yarı kalınlığı + BROW_MARGIN_MM[0] içi 1, + BROW_MARGIN_MM[1] dışı 0."""
    emb = _embedding(faces)
    mp = list(np.asarray(emb.mp_idx))
    vi, bc = np.asarray(emb.vert_idx), np.asarray(emb.bary)

    def p3(i):
        r = mp.index(i)
        return (verts[vi[r]] * bc[r][:, None]).sum(0)

    w = np.zeros(len(verts))
    for up, lo in zip(MP_BROW_UP, MP_BROW_LO):
        if any(i not in mp for i in up + lo):
            continue
        U, L = np.array([p3(i) for i in up]), np.array([p3(i) for i in lo])
        M = (U + L) / 2
        half = float(np.linalg.norm(U - L, axis=1).mean() / 2)
        # Orta çizgiye (parçalı doğru) en yakın uzaklık
        d = np.full(len(verts), np.inf)
        for a, b in zip(M[:-1], M[1:]):
            ab = b - a
            t = np.clip(((verts - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
            d = np.minimum(d, np.linalg.norm(verts - (a + t[:, None] * ab), axis=1))
        lo_m, hi_m = half + BROW_MARGIN_MM[0] / 1000, half + BROW_MARGIN_MM[1] / 1000
        w = np.maximum(w, np.clip((hi_m - d) / (hi_m - lo_m), 0, 1))
    return w


def _warp_field(verts, l3, disp, fixed, sigma):
    """Landmark kaymalarını mesh köşelerine yayar (3B Gauss RBF, düzenlileştirmeli).

    l3 (K, 3) nokta konumu (m), disp (K, 2) piksel kayması, fixed (K,) True → hedef 0 (burun).
    Dönüş (V, 2): her köşenin kayması; noktalardan ~3σ uzakta 0'a iner.
    """
    if len(l3) == 0:
        return np.zeros((len(verts), 2))
    d = np.where(fixed[:, None], 0.0, disp)
    s2 = 2.0 * sigma * sigma
    K = np.exp(-((l3[:, None] - l3[None]) ** 2).sum(-1) / s2)
    alpha = np.linalg.solve(K + WARP_REG * np.eye(len(l3)), d)
    Kv = np.exp(-((verts[:, None] - l3[None]) ** 2).sum(-1) / s2)
    return Kv @ alpha


def _landmark_shift(verts, faces, fn, scene, emb, nose_w, Rt, f, pts, hw):
    """Bir fotoğraf için köşe başına (V, 2) piksel kayması + ölçülen ham kaymalar (teşhis için)."""
    import open3d as o3d

    R, t = Rt[:, :3], Rt[:, 3]
    h, w = float(hw[0]), float(hw[1])
    l3 = (verts[emb.vert_idx] * emb.bary[..., None]).sum(1)
    C = -R.T @ t
    dvec = C - l3
    dist = np.linalg.norm(dvec, axis=1)
    dvec /= dist[:, None]
    cos = (fn[emb.faces] * dvec).sum(1)
    rays = o3d.core.Tensor(np.concatenate([l3 + dvec * 1e-4, dvec], 1).astype(np.float32))
    hit = scene.cast_rays(rays)["t_hit"].numpy()
    vis = (cos > WARP_MIN_COS) & (~np.isfinite(hit) | (hit > dist - 2e-3))
    pc = l3 @ R.T + t
    z = np.maximum(-pc[:, 2], 1e-6)
    proj = np.stack([w / 2 + f * pc[:, 0] / z, h / 2 - f * pc[:, 1] / z], 1)
    target = np.asarray(pts, np.float64)[emb.mp_idx]
    disp = target - proj
    span = float(np.linalg.norm(target.max(0) - target.min(0)))
    cap = WARP_MAX_FRAC * span
    mag = np.linalg.norm(disp, axis=1)
    vis &= mag < 2.0 * cap                                     # çok uzak = MediaPipe hatası, kullanılmaz
    disp *= np.minimum(1.0, cap / np.maximum(mag, 1e-9))[:, None]
    fixed = nose_w[emb.vert_idx].max(1) > WARP_NOSE_W
    keep = vis | fixed                                         # görünmeyen burun noktası da 0'a sabit kalır
    field = _warp_field(verts, l3[keep], disp[keep], fixed[keep], WARP_SIGMA_MM / 1000.0)
    return field, mag[vis & ~fixed]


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
    atlas = xatlas.Atlas()
    atlas.add_mesh(vw, faces.astype(np.uint32))
    po = xatlas.PackOptions()
    po.padding = UV_GAP_PX
    po.resolution = TEX_SIZE
    po.bilinear = True
    atlas.generate(pack_options=po)
    vmapping, ft, vt = atlas[0]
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


def _bake(verts, faces, fitted, inputs, views=None, lms=None):
    import cv2
    import open3d as o3d

    from core.landmarks import load_rgb

    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)
    vt, ft = uv_layout(faces)
    ys, xs, fid, P, bary = _texel_points(verts, faces, vt, ft, TEX_SIZE)
    n = len(P)

    fn_raw = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    fn = fn_raw / (np.linalg.norm(fn_raw, axis=1, keepdims=True) + 1e-12)
    # Ağırlık için yumuşak normal (köşe normallerinin barisentrik karışımı). Üçgenin düz normaliyle ağırlık
    # üçgenden üçgene sıçrıyor, fotoğraflar arası renk farkı düz kenarlı üçgen lekeler bırakıyordu (burun altı).
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn_raw)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    N = (vn[faces[fid]] * bary[..., None]).sum(1)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(verts.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))

    names = [a for a in (views or inputs) if a in inputs and f"cam_{a}" in fitted]
    if not names:
        raise ValueError("Doku için kamerası olan fotoğraf yok")

    # Göz küresi doku pikselleri: kafadan ayrı bileşenler (FLAME: 3931 kafa + 2 × 546 göz)
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, comp = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])),
                                                 shape=(len(verts), len(verts))), directed=False)
    eyeball_t = comp[faces[fid, 0]] != np.bincount(comp).argmax()

    warp_ok = WARP and lms is not None
    if warp_ok:
        try:
            emb = _embedding(faces)
            nose_w = _nose_vertex_weight(len(verts))
        except Exception:  # noqa: BLE001  — embedding/bölge dosyası yoksa eğmesiz devam
            warp_ok = False
    warp_px = {}

    # 1) Her fotoğraf için doku piksellerinin rengi ve ağırlığı (cos^p × görünürlük × arka plan değil)
    cols, wts, coss, ramps = {}, {}, {}, {}
    for a in names:
        Rt = np.asarray(fitted[f"cam_{a}"], np.float64)
        f = float(fitted[f"f_{a}"])
        R, t = Rt[:, :3], Rt[:, 3]
        field = None
        if warp_ok and f"{a}_pts" in lms and f"{a}_hw" in lms:
            try:                                               # eğme hatası dokuyu bozmasın: o fotoğraf eğmesiz
                field, raw = _landmark_shift(verts, faces, fn, scene, emb, nose_w, Rt, f, lms[f"{a}_pts"], lms[f"{a}_hw"])
                warp_px[a] = float(np.median(raw)) if len(raw) else 0.0
            except Exception:  # noqa: BLE001
                field = None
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
        if field is not None:                                  # rengi fotoğraftaki özelliğin gerçek yerinden al
            D = (field[faces[fid[vis]]] * bary[vis][..., None]).sum(1)
            u, v = u + D[:, 0], v + D[:, 1]
        inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        idx, u, v = vis[inside], u[inside], v[inside]
        ept = np.asarray(lms[f"{a}_pts"], np.float64) if lms is not None and f"{a}_pts" in lms else None
        if ept is not None and len(ept) > max(MP_EYE_L + MP_EYE_R):   # göz küresi: yalnız fotoğraftaki göz açıklığından
            em = np.zeros((h, w), np.uint8)
            for ring in (MP_EYE_L, MP_EYE_R):
                cv2.fillPoly(em, [np.round(ept[ring]).astype(np.int32)], 1)
            span = float(np.linalg.norm(ept.max(0) - ept.min(0)))
            r = max(1, int(round(EYE_ERODE_PX * span / 1024)))
            em = cv2.erode(em, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
            eb = eyeball_t[idx]
            ok_eye = em[np.clip(np.round(v).astype(int), 0, h - 1), np.clip(np.round(u).astype(int), 0, w - 1)] > 0
            keep = ~eb | ok_eye
            idx, u, v = idx[keep], u[keep], v[keep]
        if bg is not None:                                     # modelin fotoğraftaki kişiden taşan yeri: duvar rengi
            keep = np.linalg.norm(_bilinear(lab, u, v) - bg, axis=1) > BG_DIST
            idx, u, v = idx[keep], u[keep], v[keep]
        c = np.zeros((n, 3))
        c[idx] = _bilinear(img, u, v)
        wv = np.zeros(n)
        wv[idx] = cos[idx] ** WEIGHT_POW
        # Görünürlük kenarında yumuşak geçiş: UV'de kenara uzaklıkla artan rampa
        # UV adası dışı (boşluk) kenar sayılmaz: yoksa UV dikişi (burun sırtı ve kolumella boyunca) görünürlük
        # kenarı gibi davranıp ön fotoğrafın payını dikişte ~0'a indiriyor, çizgi bırakıyordu
        m = np.ones((TEX_SIZE, TEX_SIZE), np.uint8)
        m[ys, xs] = 0
        m[ys[idx], xs[idx]] = 1
        ramp = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 3) / FEATHER_PX, 0, 1)[ys, xs]
        wts[a] = wv * (0.05 + ramp)
        cols[a] = c
        coss[a] = np.where(wv > 0, cos, 0.0)
        ramps[a] = np.where(wv > 0, ramp, 0.0)

    # 1b) Alt boyun: ten rengine (renk tonu) uymayan örnekler (tişört, yaka, lanyard) alınmaz
    w0 = (np.load(config.FLAME_NPZ)["weights"][:, 0][faces[fid]] * bary).sum(1)   # FLAME kök eklemi = alt boyun
    neck = w0 > NECK_W0
    ref_a = "front" if "front" in names else names[0]
    face_t = (wts[ref_a] > 0.3) & ~neck
    if face_t.sum() > 1000:
        def lab(c):
            return cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8)[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)

        skin = np.median(lab(cols[ref_a][face_t]), 0)
        for a in names:
            nk = np.where(neck & (wts[a] > 0))[0]
            if len(nk):
                c = lab(cols[a][nk])
                bad = (np.linalg.norm(c[:, 1:] - skin[1:], axis=1) > NECK_AB_DIST) | (c[:, 0] > skin[0] + NECK_L_UP)
                wts[a][nk[bad]] = 0.0

    # 1c) Burun deliği: delik içi ve çevresi (delik dışına düşen koyu delik gölgesi alınmaz; rengi saklanır)
    nos = None
    if NOSTRIL:
        wv_n = _nostril_weights(len(verts))
        if wv_n is not None and (wv_n > 0.5).any():
            from scipy.spatial import cKDTree
            inside = (wv_n[faces[fid]] * bary).sum(1)
            dn, _ = cKDTree(verts[wv_n > 0.5]).query(verts)
            zone_v = (dn < NOSTRIL_ZONE_MM / 1000) & (wv_n < 0.05)
            zone = (zone_v[faces[fid]].astype(np.float64) * bary).sum(1) > 0.5
            ref_n = "front" if "front" in names else names[0]

            def lab_(c):
                return cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8)[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)

            skin_t = zone & (wts[ref_n] > 0.05)
            if skin_t.sum() > 50:
                skin_L = float(np.median(lab_(cols[ref_n][skin_t])[:, 0]))
                dark_c = []
                for a in names:
                    z = np.where((zone | (inside > 0.2)) & (wts[a] > 0))[0]
                    if len(z):
                        dk = lab_(cols[a][z])[:, 0] < skin_L - NOSTRIL_DARK_L
                        dark_c.append(cols[a][z[dk]])
                        zz = z[dk & zone[z]]
                        wts[a][zz] = 0.0                       # deliğin dışındaki koyu leke: komşu tenle dolacak
                # Burun tabanı/kanat içi: ön fotoğraf neredeyse görmez, çapraz fotoğraf model burnunun fotoğraftaki
                # burnun biraz dışına düştüğü yerde gölgeli duvar rengi alıyordu (kolumellada açık gri çizgi):
                # renksiz (duvar gibi) ve koyu olmayan örnek alınmaz
                skin_lab_ = np.median(lab_(cols[ref_n][skin_t]), 0)
                skin_ch = float(np.hypot(skin_lab_[1] - 128, skin_lab_[2] - 128))
                try:
                    near_nose = ((_nose_vertex_weight(len(verts))[faces[fid]] * bary).sum(1) > 0.05) | zone | (inside > 0)
                except Exception:  # noqa: BLE001
                    near_nose = zone | (inside > 0)
                for a in names:
                    z = np.where(near_nose & (wts[a] > 0))[0]
                    if len(z):
                        lz = lab_(cols[a][z])
                        grey = (np.hypot(lz[:, 1] - 128, lz[:, 2] - 128) < NOSE_GREY_CHROMA * skin_ch) & (lz[:, 0] > skin_L - NOSTRIL_DARK_L)
                        wts[a][z[grey]] = 0.0
                dark_c = np.concatenate(dark_c) if dark_c else np.zeros((0, 3))
                skin_rgb = np.median(cols[ref_n][skin_t], 0)
                dark = np.median(dark_c, 0) if len(dark_c) >= 20 else skin_rgb * 0.35
                nos = (inside, dark)

    # 2) Pozlama/renk eşitleme: her fotoğraf, ön fotoğrafla ortak görülen yerlerde ona uydurulur
    ref = "front" if "front" in names else names[0]
    gains = {}
    for a in names:
        both = (wts[a] > 0.2) & (wts[ref] > 0.2) if a != ref else np.zeros(n, bool)
        if both.sum() >= 500:
            g = np.median(cols[ref][both], 0) / np.maximum(np.median(cols[a][both], 0), 1.0)
            gains[a] = np.clip(g, 0.75, 1.33)
            cols[a] = cols[a] * gains[a]

    # 2b) Ön öncelik (pozlama eşitlemesinden sonra: eşitleme ortak görülen alanı kullanır)
    if "front" in names and len(names) > 1:
        t = np.clip((coss["front"] - FRONT_LO) / (FRONT_HI - FRONT_LO), 0.0, 1.0)
        own = t * t * (3.0 - 2.0 * t) * ramps["front"]          # ön fotoğrafın sahipliği (görünürlük kenarında 0)
        for a in names:
            if a != "front":
                wts[a] = wts[a] * (1.0 - own)
                wts[a][eyeball_t] = 0.0                       # göz küresi yalnız ön fotoğraftan (iris/yansıma tutarlı)
    brow_t = None
    if BROW_FRONT_ONLY and "front" in names:
        try:
            bw = _brow_vertex_weight(verts, faces)
            brow_t = (bw[faces[fid]] * bary).sum(1)
            # Ön fotoğrafın kaşa yatık baktığı yerde (kaş kuyruğu) ön tek başına alınmaz: orada fotoğraf
            # gerilmiş/gri örnekliyor; normal harmanlama kalır
            fc = np.clip((coss["front"] - BROW_FRONT_COS[0]) / (BROW_FRONT_COS[1] - BROW_FRONT_COS[0]), 0, 1)
            only = brow_t * fc * fc * (3 - 2 * fc)
            for a in names:
                if a != "front":
                    wts[a] = wts[a] * (1.0 - only)
        except Exception:  # noqa: BLE001  — embedding yoksa eski harmanlama
            brow_t = None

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
    if nos is not None:                                        # delik içi: fotoğraftaki delik rengi, derine doğru koyu
        inside, dark = nos
        target = dark[None] * (1.0 - NOSTRIL_DEEP * inside[:, None])
        col = col * (1 - inside[:, None]) + target * inside[:, None]

    tex = np.zeros((TEX_SIZE, TEX_SIZE, 3), np.uint8)
    tex[ys, xs] = np.clip(col, 0, 255).astype(np.uint8)
    if brow_t is not None and BROW_SHARPEN > 0:                # kaş kılları belirgin olsun (unsharp mask)
        f32 = tex.astype(np.float32)
        blur = cv2.GaussianBlur(f32, (0, 0), BROW_SHARPEN_SIGMA * _PX)
        bm = np.zeros((TEX_SIZE, TEX_SIZE), np.float32)
        bm[ys, xs] = brow_t
        sharp = f32 + BROW_SHARPEN * bm[..., None] * (f32 - blur)
        tex[ys, xs] = np.clip(sharp[ys, xs], 0, 255).astype(np.uint8)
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
    out.update({f"warp_px_{a}": np.float32(x) for a, x in warp_px.items()})   # ölçülen ortanca kayma (teşhis)
    return out
