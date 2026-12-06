"""Adım 3a (ana yol): burnu kişiye özgü yapma. Sahibi: A.

Oturtma (fit) yalnız 105 genel noktayla yapılır; bunların ~11'i burunda, bu yüzden burun
FLAME ortalamasına yakın kalır.

ANA YOL (2026-12-06'dan beri) = refine(): ORTAK OTURTMA, bütün görünümler tek amaç fonksiyonunda payıyla
(ön %50, diğerleri eşit; ayrıntı dosya ortasındaki "ORTAK OTURTMA" notunda). Aşağıdaki paragraf eski siluet yolu:
ESKİ YOL: ±45° fotoğraflarda burun ucu/sırtı arka plana karşı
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
Üstten/alttan (extras=core/extra_cams çıktısı): MediaPipe noktaları ve fotoğraf kenarlarıyla çaprazlar gibi
kullanılır (USE_TOP_BOTTOM). Görünüm payları VIEW_SHARE_FRONT ile (ön %50, diğerleri eşit; 2026-12-06).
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
REF_SPAN_PX = 620.0     # test fotoğraflarında (1200×1600) yüz noktalarının köşegeni ~590–660 px
ROUNDS = 8
ITERS_PER_ROUND = 120
W_SIL = 1.0
W_FRONT = 1.0
W_SIL_LAP = 300.0
W_SIL_MAG = 1.0
MAX_TIP_MM = 11.0      # güvenlik freni: burun ucu bundan fazla oynarsa şüpheli (test: normal ~7, karışık arka plan ~14)
MAX_MOVE_MM = 35.0     # güvenlik freni: herhangi bir köşe bundan fazla oynarsa kesin bozulma
ON_OUTLINE_PX = 5.0   # kontur köşesi dış çizgiye bu kadar yakınsa siluet sayılır (REF_SPAN_PX ölçeğinde)
NO_GAIN_RATIO = 0.9    # güvenlik freni: siluet hatası en az %10 azalmalı
# Görünüm payları (Sena, 2026-12-06): ön fotoğraf %50; kalan %50 kullanılan diğer görünümlere (çaprazlar, profiller,
# üstten, alttan) EŞİT bölünür. Ön terim burnun önden izdüşümünü sabit tutar (önden şekil zaten ön fotoğrafa oturtuldu).
# Ölçek: 3 fotoğrafta (ön + 2 çapraz) eski davranışla aynı (ön 1, her çapraz 1).
VIEW_SHARE_FRONT = 0.5
_BASE_SHARE = 0.25     # eski ayarda bir çaprazın payı → ağırlık 1
USE_TOP_BOTTOM = True  # üstten/alttan fotoğraf burun siluetine katılsın mı (False: yalnız dokuda)
EXTRA_VIEWS = ("top", "bottom")
# Burun alt bölgesi noktaları (Sena, 2026-12-06): delik halkası, kanat, uç, kolumella için ek MediaPipe↔FLAME
# eşlemesi (core/nose_lmk.json, scripts/build_nose_lmk.py). Yalnız ön ve alttan fotoğrafta: çaprazda MediaPipe
# burun noktaları yanıltıcı (refine_landmarks denemesi, uç sarkıyordu). Ön sabitleme bu noktaların çevresinde gevşer.
# ORTAK OTURTMA (Sena, 2026-12-06): "eklenen bütün resimler modele katkı sağlasın, ağırlıkla optimumu bulalım".
# Önceden burnu yanda yalnız profil, önde yalnız ön fotoğraf belirliyordu; ~30° çaprazda burun yüzün dış çizgisini
# kırmadığı için çapraz siluet hedefi hiç oluşmuyordu (128 kontur kenarı, 0 hedef). Şimdi tek bir amaç fonksiyonu:
#   ön:        burun alt noktaları (core/nose_lmk.json) + noktasız yerlerde önden izdüşüm sabitlemesi
#   çaprazlar: burun konturu (dış çizgi + yanağın önündeki görünür iç kontur), fotoğraf kenarına
#   profiller: burun silueti, temiz siluet maskesinin kenarına
#   üst/alt:   burun alt noktaları + görünür burun konturu
# Görünüm payı: ön VIEW_SHARE_FRONT, kalan kullanılan görünümlere eşit. Her görünümde hata yüz boyunun %1'i
# birimine ölçeklenir (fotoğraf boyutu farkı payı bozmasın) ve dayanıklı (Cauchy) kayıpla toplanır: tek bir
# fotoğraftaki yanlış nokta/kenar sonucu sürükleyemez. Aşama ve geri alma yok; yalnız bozulma freni.
NOSE_LMK = True
NOSE_LMK_VIEWS = ("front", "bottom")   # çaprazda MediaPipe burun noktaları yanıltıcı (uç sarkıyordu); üstten delikler
                                       # görünmez, noktalar tahmin → üstten yalnız kontur
ROBUST_C = 2.0          # Cauchy ölçeği (yüz boyunun %1'i birimi); bunun üstündeki hatalar giderek az sayılır
W_HOLD = 0.5            # ön: noktası olmayan burun köşelerinin önden izdüşümünü koru (sırt, kök)
NOSE_LMK_FREE_MM = 8.0  # bu noktalara bu uzaklıktaki köşelerde ön sabitleme kalkar (uzakta tam)
INTERIOR_SIL = True     # çapraz/üst/altta yanağın önündeki görünür burun konturu da hedef
INTERIOR_SEARCH = (-12, 12)   # iç konturda normal boyunca arama (px, REF_SPAN_PX ölçeği)
VIS_TOL_MM = 1.0        # ışın bu kadar erken çarparsa kontur noktası görünmez
JOINT_ROUNDS = 8
JOINT_ITERS = 120
# Düzgünlük: payların toplamı 1 (eski ayarda veri ağırlıkları toplamı 3 idi) → /3 = 100 eski oran. 100'de burun sırtı
# kemeri (~1,5 mm) bastırılıyordu (başörtülü set, 2026-12-06: kemer yerinde model 0,6 mm içeride, uç üstünde 0,7–1,4 mm
# dışarıda) → 25. Yüzey pürüzlenirse 50.
W_JOINT_LAP = 25.0
# Profilde burun sırtı ağırlığı: kemer yalnız profilde görünür; profilin payı aynı kalır, içinde sırt örnekleri bu kat
# ağır sayılır (orta çizgi, uçtan DORSUM_Y_MM yukarıya kadar, uçtan DORSUM_Z_MM gerideye kadar).
W_DORSUM = 5.0         # 3'te başörtülü sette kemerin yarısı (~0,5 mm) eksik kaldı (2026-12-06)
# Kamera kayma payı: ön dışındaki her görünüme 2B görüntü kayması (ana nokta kayması) serbest parametre. İki profil
# kamerası birbirine göre 1,5–2 mm kayık oturuyordu (başörtülü: sağ profil sırtı her yerde ~1 mm dışarıda, sol ~1 mm
# içeride buluyordu) → sabit fark burna değil kameraya yüklensin, görünümler yalnız ŞEKİLDE anlaşsın.
CAM_SHIFT = True
# Sırt çizgisi hedefi (Sena, 2026-12-06: başörtülüde kemer hâlâ düz). Profil konturu bütün burun kenarına yayılır ve
# Cauchy kaybıyla küçük farkı bastırır; burada orta çizgideki sırt köşeleri (uçtan SIRT_Y_MM) tek tek, 3B'de sırt
# normali boyunca profil silüetine çekilir (her profil görünümünde ayrı terim, payı o profilin içinde).
SIRT = True
SIRT_Y_MM = (1.0, 42.0)
SIRT_X_MM = 1.5          # orta çizgi aralığı
SIRT_SEARCH_MM = 5.0     # silüet arama (normal boyunca ±)
SIRT_C_MM = 3.0          # dayanıklı kayıp ölçeği (mm); kemer farkı 0,5–1,5 mm → tam kare bölgede
LAP_DORSUM = 0.3         # sırt şeridinde (|x| < DORSUM_X_MM) düzgünlük cezası bu kat
W_CAM_SHIFT = 0.02      # kayma cezası (yüz boyunun %1'i biriminde, kare); 1 birim kayma ~ 1 birim hatanın %2'si
CAM_SHIFT_MAX_MM = 3.0  # üst sınır (burun ucu derinliğinde); fazlası kamera hatası değil, tutarsız fotoğraf
DORSUM_LMK_Y_MM = 8.0   # nose_lmk.json'da uçtan bu kadar yukarıdaki noktalar (sırt yan duvarı) yalnız ön görünümde
DORSUM_X_MM = 6.0
DORSUM_Y_MM = (3.0, 40.0)
DORSUM_Z_MM = 25.0
W_JOINT_MAG = 1.0 / 3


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
    uv = uv + c.get("off", 0.0)          # ortak oturtmadaki kamera kayması (görüntü düzleminde)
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


def contour_targets(v, faces, pairs, region, c, scene, search=INTERIOR_SEARCH, step_px=6.0):
    """Görünür burun konturu (dış çizgi + iç) boyunca örnekler ve fotoğraftaki kenar hedefleri.

    Kontur kenarı: bir yanındaki üçgen kameraya bakan, öbürü bakmayan kenar. Görünürlük: kameradan örnek noktaya
    atılan ışın ondan önce kafaya çarpmamalı (scene: open3d RaycastingScene, güncel köşelerle). Dış 2D normal,
    kameraya bakan üçgenden uzağa doğru. Dönüş edge_targets ile aynı: (ia, ib, t, nrm, tgt) ya da None.
    """
    import open3d as o3d

    Rt, f, w, h, px = c["Rt"], c["f"], c["w"], c["h"], c["px"]
    uv, pc = _project_np(v, Rt, f, w, h)
    uv = uv + c.get("off", 0.0)          # ortak oturtmadaki kamera kayması
    E, F1, F2 = pairs
    tri = pc[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    facing = (n * -tri.mean(1)).sum(1) > 0
    sel = (facing[F1] != facing[F2]) & region[E[:, 0]] & region[E[:, 1]]
    ce, f1, f2 = E[sel], F1[sel], F2[sel]
    if len(ce) == 0:
        return None
    front_f = np.where(facing[f1], f1, f2)
    L = np.linalg.norm(uv[ce[:, 0]] - uv[ce[:, 1]], axis=1)
    k = np.maximum(1, np.ceil(L / step_px).astype(int))
    rep = np.repeat(np.arange(len(ce)), k)
    t = np.concatenate([(np.arange(m) + 0.5) / m for m in k]).astype(np.float32)
    ia, ib = ce[rep, 0], ce[rep, 1]
    p2 = uv[ia] * (1 - t[:, None]) + uv[ib] * t[:, None]
    p3 = v[ia] * (1 - t[:, None]) + v[ib] * t[:, None]
    # görünürlük
    C = -Rt[:, :3].T @ Rt[:, 3]
    d = p3 - C
    dist = np.linalg.norm(d, axis=1)
    rays = np.concatenate([np.repeat(C[None], len(d), 0), d / dist[:, None]], 1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    vis = hit >= dist - VIS_TOL_MM / 1000
    ok_in = (p2[:, 0] > 0) & (p2[:, 0] < w - 1) & (p2[:, 1] > 0) & (p2[:, 1] < h - 1)
    keep = vis & ok_in
    if not keep.any():
        return None
    ia, ib, t, p2, rep = ia[keep], ib[keep], t[keep], p2[keep], rep[keep]
    # dış normal: kenara dik, kameraya bakan üçgenin ağırlık merkezinden uzağa
    e2 = uv[ce[rep, 1]] - uv[ce[rep, 0]]
    nrm = np.stack([-e2[:, 1], e2[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    cen = uv[faces[front_f[rep]]].mean(1)
    nrm *= np.sign(((p2 - cen) * nrm).sum(1))[:, None] + (((p2 - cen) * nrm).sum(1) == 0)[:, None]
    s = np.arange(round(search[0] * px), round(search[1] * px) + 1, dtype=np.float32)
    q = p2[:, None, :] + s[None, :, None] * nrm[:, None, :]
    g = np.abs(_sample(c["gx"], q) * nrm[:, None, 0] + _sample(c["gy"], q) * nrm[:, None, 1])
    g = g * (1.0 - 0.5 * np.abs(s) / max(abs(s[0]), s[-1]))[None]
    best = g.argmax(1)
    ok = g[np.arange(len(p2)), best] > c["smin_in"]
    tgt = p2 + s[best][:, None] * nrm
    if not ok.any():
        return None
    return (ia[ok], ib[ok], t[ok], nrm[ok].astype(np.float32), tgt[ok].astype(np.float32))


def _robust(r2):
    """Cauchy kaybı; r2 = ölçeklenmiş hata kare."""
    return ROBUST_C ** 2 * torch.log1p(r2 / ROBUST_C ** 2)


def refine(verts, fitted: dict, lms: dict, inputs: dict, faces: np.ndarray | None = None,
           device: str = "cuda", profiles: dict | None = None, extras: dict | None = None) -> dict:
    """Ortak oturtma: bütün görünümler (ön, çaprazlar, profiller, üst/alt) tek amaç fonksiyonunda, paylarıyla."""
    import json
    from pathlib import Path

    import cv2
    import open3d as o3d

    from core.landmarks import load_rgb

    if faces is None:
        from app import config
        faces = np.load(config.FLAME_NPZ)["f"].astype(np.int64)
    verts = np.asarray(verts, np.float32)
    views = [k[4:] for k in fitted if k.startswith("cam_") and f"{k[4:]}_pts" in lms]
    if not views:
        return {"verts": verts}
    front = min(views, key=lambda a: abs(float(lms[f"{a}_yaw"])))
    oblq = [a for a in views if a != front and a in inputs and abs(float(lms[f"{a}_yaw"])) >= SIL_MIN_YAW]
    profiles = profiles or {}
    prof = [k[4:] for k in profiles if k.startswith("cam_") and k[4:] not in views]
    extras = extras or {}
    xtra = [a for a in EXTRA_VIEWS if USE_TOP_BOTTOM and f"cam_{a}" in extras and f"{a}_pts" in lms and a in inputs]
    others = oblq + prof + xtra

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
    # Sırt orta çizgisi: her 1 mm yükseklikte en öndeki orta çizgi köşesi, aşağıdan yukarı
    dy_r = (verts[region, 1] - tip[1]) * 1000
    cand = region[(np.abs(verts[region, 0] - tip[0]) * 1000 < SIRT_X_MM) & (dy_r > SIRT_Y_MM[0]) & (dy_r < SIRT_Y_MM[1])
                  & ((tip[2] - verts[region, 2]) * 1000 < 30)]
    mid = {}
    for vi in cand:
        b = int((verts[vi, 1] - tip[1]) * 1000)
        if b not in mid or verts[vi, 2] > verts[mid[b], 2]:
            mid[b] = vi
    sirt_vi = np.array([mid[b] for b in sorted(mid)], np.int64)
    lap_w = np.ones(len(region), np.float32)
    dors_r = (np.abs(verts[region, 0] - tip[0]) * 1000 < DORSUM_X_MM) & (dy_r > 0) & (dy_r < DORSUM_Y_MM[1])
    lap_w[dors_r] = LAP_DORSUM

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
    lap_w_t = torch.as_tensor(lap_w, device=dev)

    def _span(ad):
        return float(np.linalg.norm(lms[f"{ad}_pts"].max(0) - lms[f"{ad}_pts"].min(0)))

    def _depth(Rt):
        return -float((Rt[:, :3] @ tip + Rt[:, 3])[2])

    Rf = fitted[f"cam_{front}"].astype(np.float32)
    diag_m = _span(front) * _depth(Rf) / float(fitted[f"f_{front}"])

    def cam(ad):
        if ad in prof:
            Rt = np.asarray(profiles[f"cam_{ad}"], np.float32)
            hh, ww = (float(x) for x in profiles[f"hw_{ad}"])
            f_ = float(profiles[f"f_{ad}"])
            span = diag_m * f_ / max(_depth(Rt), 0.05)
        elif ad in xtra:
            Rt = np.asarray(extras[f"cam_{ad}"], np.float32)
            hh, ww = (float(x) for x in lms[f"{ad}_hw"])
            f_ = float(extras[f"f_{ad}"])
            span = _span(ad)
        else:
            Rt = fitted[f"cam_{ad}"].astype(np.float32)
            hh, ww = (float(x) for x in lms[f"{ad}_hw"])
            f_ = float(fitted[f"f_{ad}"])
            span = _span(ad)
        return dict(Rt=Rt, R=torch.as_tensor(Rt[:, :3], device=dev), t=torch.as_tensor(Rt[:, 3], device=dev),
                    f=f_, w=ww, h=hh, scale=100.0 / span, span=span, px=float(np.clip(span / REF_SPAN_PX, 0.25, 4.0)))

    cams = {a: cam(a) for a in [front] + others}
    share = {front: VIEW_SHARE_FRONT if others else 1.0}
    for a in others:
        share[a] = (1.0 - VIEW_SHARE_FRONT) / len(others)
    print("[nose_contour] görünüm payları: " + ", ".join(f"{a} %{share[a] * 100:.1f}" for a in cams))

    # Kenar görüntüleri (ön dışındaki görünümler)
    for a in others:
        c = cams[a]
        if a in prof:
            g = cv2.resize(np.asarray(profiles[f"tmask_{a}"], np.float32), (int(c["w"]), int(c["h"])),
                           interpolation=cv2.INTER_LINEAR) * 255.0
        else:
            g = cv2.cvtColor(load_rgb(inputs[a])[0], cv2.COLOR_RGB2GRAY).astype(np.float32)
        if a in prof:
            c["fg"] = g > 127.5                          # silüet (sırt çizgisi hedefi)
        g = cv2.GaussianBlur(g, (0, 0), max(0.8, 2 * c["px"]))
        c["gx"], c["gy"] = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        mag = np.hypot(c["gx"], c["gy"])
        c["smin"] = float(0.3 * np.percentile(mag[mag > 1e-3], 99)) if a in prof else float(np.percentile(mag, 90))
        c["smin_in"] = float(np.percentile(mag, 75))

    # Burun alt noktaları (ön, üst, alt)
    lmk = {}
    hold_w = torch.ones(len(region), device=dev)
    if NOSE_LMK:
        nl = json.loads(Path(__file__).with_name("nose_lmk.json").read_text(encoding="utf-8"))
        l_mp = np.asarray(nl["mp_idx"], np.int64)
        l_vi = faces[np.asarray(nl["faces"], np.int64)]
        l_b = np.asarray(nl["bary"], np.float32)
        ins = region_mask[l_vi].all(1)
        l_mp, l_vi, l_b = l_mp[ins], l_vi[ins], l_b[ins]
        # Sırt noktaları (uçtan DORSUM_LMK_Y_MM yukarıda) yalnız önden: alttan sırt ucun arkasında, görünmez
        l_y = ((verts[l_vi] * l_b[..., None]).sum(1)[:, 1] - tip[1]) * 1000
        for a in cams:
            if a in NOSE_LMK_VIEWS or (a == front and "front" in NOSE_LMK_VIEWS):
                if f"{a}_pts" in lms and len(l_mp):
                    m = np.ones(len(l_mp), bool) if a == front else l_y < DORSUM_LMK_Y_MM
                    lmk[a] = dict(vi=torch.as_tensor(l_vi[m], device=dev), b=torch.as_tensor(l_b[m], device=dev),
                                  tgt=torch.as_tensor(lms[f"{a}_pts"][l_mp[m]], device=dev, dtype=torch.float32))
        if front in lmk:
            lp = (verts[l_vi] * l_b[..., None]).sum(1)
            dmin = np.linalg.norm(verts[region][:, None] - lp[None], axis=2).min(1) * 1000
            hold_w = torch.as_tensor(np.clip(dmin / NOSE_LMK_FREE_MM, 0, 1) ** 2, device=dev, dtype=torch.float32)
    fc = cams[front]
    uv_front0, _ = project(V[reg_t], fc["R"], fc["t"], fc["f"], fc["w"] / 2, fc["h"] / 2)

    def view_terms(v, a, sil):
        """Görünümün terimleri: {ad: ortalama dayanıklı hata}. sil: o turun kontur hedefleri."""
        c = cams[a]
        out = {}
        sh = shift[a] if a in shift else 0.0
        if a in lmk:
            L = lmk[a]
            uv, _ = project((v[L["vi"]] * L["b"][..., None]).sum(1), c["R"], c["t"], c["f"], c["w"] / 2, c["h"] / 2)
            out["nokta"] = _robust(((uv + sh - L["tgt"]) * c["scale"]).pow(2).sum(-1)).mean()
        if a in sil:
            ia, ib, tt, nrm, tgt, wgt = sil[a]
            uv, _ = project(v[ia] * (1 - tt[:, None]) + v[ib] * tt[:, None], c["R"], c["t"], c["f"], c["w"] / 2, c["h"] / 2)
            out["kontur"] = (wgt * _robust((((uv + sh - tgt) * nrm).sum(-1) * c["scale"]).pow(2))).sum() / wgt.sum()
        if ("sirt", a) in sil:
            si, sn, stg = sil[("sirt", a)]
            unit = diag_m / 100                                      # 1 birim = yüz boyunun %1'i (m)
            r = ((v[si] - stg) * sn).sum(-1) / unit
            c_ = SIRT_C_MM / 1000 / unit
            out["sirt"] = (c_ ** 2 * torch.log1p(r.pow(2) / c_ ** 2)).mean()
        if a == front:
            uvf, _ = project(v[reg_t], fc["R"], fc["t"], fc["f"], fc["w"] / 2, fc["h"] / 2)
            out["sabit"] = W_HOLD * (hold_w * ((uvf - uv_front0) * fc["scale"]).pow(2).sum(-1)).mean()
        return out

    def sirt_targets(vnp, a):
        """Orta çizgi sırt köşeleri: 3B normal ve silüetteki hedef nokta; None: yeterli hedef yok."""
        c = cams[a]
        if not SIRT or a not in prof or len(sirt_vi) < 6:
            return None
        P = vnp[sirt_vi].astype(np.float64)
        tg = np.gradient(P[:, 1:], axis=0)
        n = np.stack([np.zeros(len(P)), -tg[:, 1], tg[:, 0]], 1)     # yz düzleminde teğete dik
        n *= np.sign(n[:, 2:3] + 1e-12)                              # öne doğru
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        ts = np.arange(-SIRT_SEARCH_MM, SIRT_SEARCH_MM + 1e-6, 0.1) / 1000
        Q = P[:, None] + ts[None, :, None] * n[:, None]
        uv, _ = _project_np(Q.reshape(-1, 3), c["Rt"], c["f"], c["w"], c["h"])
        uv = uv + c.get("off", 0.0)
        H, W = c["fg"].shape
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
        vi_ = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
        fg = c["fg"][vi_, ui].reshape(len(P), len(ts))
        keep, off = [], []
        for k in range(len(P)):
            tr = np.where(fg[k, :-1] & ~fg[k, 1:])[0]             # içeriden dışarı geçiş
            if not len(tr):
                continue
            j = tr[np.argmin(np.abs(ts[tr]))]
            keep.append(k)
            off.append((ts[j] + ts[j + 1]) / 2)
        if len(keep) < 6:
            return None
        keep = np.asarray(keep)
        tgt = P[keep] + np.asarray(off)[:, None] * n[keep]
        return (torch.as_tensor(sirt_vi[keep], device=dev), torch.as_tensor(n[keep], device=dev, dtype=torch.float32),
                torch.as_tensor(tgt, device=dev, dtype=torch.float32))

    def targets(vnp):
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(vnp.astype(np.float32)), o3d.core.Tensor(head_faces.astype(np.uint32)))
        sil = {}
        for a in others:
            c = cams[a]
            c["off"] = shift[a].detach().cpu().numpy() if a in shift else 0.0
            r = edge_targets(vnp, head_faces, faces, pairs, region_mask, c) if a in prof else None
            if r is None and a not in prof and INTERIOR_SIL:
                r = contour_targets(vnp, faces, pairs, region_mask, c, scene)
            if r is not None and len(r[0]):
                ia, ib, tt = r[0], r[1], r[2]
                p3 = vnp[ia] * (1 - tt[:, None]) + vnp[ib] * tt[:, None]
                wgt = np.ones(len(ia), np.float32)
                if a in prof:
                    dy = (p3[:, 1] - tip[1]) * 1000
                    dors = ((np.abs(p3[:, 0] - tip[0]) * 1000 < DORSUM_X_MM) & (dy > DORSUM_Y_MM[0])
                            & (dy < DORSUM_Y_MM[1]) & ((tip[2] - p3[:, 2]) * 1000 < DORSUM_Z_MM))
                    wgt[dors] = W_DORSUM
                sil[a] = tuple(torch.as_tensor(x, device=dev) for x in (*r, wgt))
            st = sirt_targets(vnp, a)
            if st is not None:
                sil[("sirt", a)] = st
        return sil

    def data_loss(v, sil):
        tot, per = 0.0, {}
        for a in cams:
            tm = view_terms(v, a, sil)
            if not tm:
                continue
            lv = sum(tm.values()) / len(tm)
            if a in shift:
                lv = lv + W_CAM_SHIFT * (shift[a] * cams[a]["scale"]).pow(2).sum()
            tot = tot + share[a] * lv
            per[a] = {k: float(x) for k, x in tm.items()}
        return tot, per

    diag = {}
    D = torch.zeros(len(region), 3, device=dev, requires_grad=True)
    shift = {a: torch.zeros(2, device=dev, requires_grad=True) for a in others} if CAM_SHIFT else {}
    opt = torch.optim.Adam([D], lr=2e-4)
    opt_s = torch.optim.Adam(list(shift.values()), lr=0.1) if shift else None   # px
    sil0 = targets(verts)
    with torch.no_grad():
        loss0, per0 = data_loss(V, sil0)
    for a, tm in per0.items():
        for k, x in tm.items():
            diag[f"before_{a}_{k}"] = np.float32(x)
    for rnd in range(JOINT_ROUNDS):
        with torch.no_grad():
            vcur = V.index_add(0, reg_t, D).cpu().numpy()
        sil = sil0 if rnd == 0 else targets(vcur)
        for _ in range(JOINT_ITERS):
            opt.zero_grad()
            if opt_s:
                opt_s.zero_grad()
            v = V.index_add(0, reg_t, D)
            loss, _ = data_loss(v, sil)
            Dm = D * 1000
            lap = Dm - torch.zeros_like(Dm).index_add_(0, rows, Dm[nbr_r] * nbr_in) / deg_t[:, None]
            loss = loss + W_JOINT_LAP * (lap_w_t * lap.pow(2).sum(-1)).mean() + W_JOINT_MAG * (falloff * Dm.pow(2).sum(-1)).mean()
            loss.backward()
            opt.step()
            if opt_s:
                opt_s.step()
                with torch.no_grad():
                    for a, sv in shift.items():
                        lim = CAM_SHIFT_MAX_MM / 1000 * cams[a]["f"] / max(_depth(cams[a]["Rt"]), 0.05)   # px
                        n_ = sv.norm()
                        if n_ > lim:
                            sv.mul_(lim / n_)

    for a, sv in shift.items():
        sp = sv.detach().cpu().numpy()
        mm = float(np.linalg.norm(sp)) / cams[a]["f"] * _depth(cams[a]["Rt"]) * 1000   # px → mm (burun ucu derinliğinde)
        diag[f"shift_px_{a}"] = np.float32(np.linalg.norm(sp))
        diag[f"shift_mm_{a}"] = np.float32(mm)
    if shift:
        print("[nose_contour] kamera kayması: " + ", ".join(f"{a} {float(diag[f'shift_mm_{a}']):.1f} mm" for a in shift))

    with torch.no_grad():
        out = V.index_add(0, reg_t, D).cpu().numpy()
        # aynı hedeflerle önce/sonra (karşılaştırılabilir)
        loss_same, _ = data_loss(torch.as_tensor(out, device=dev), sil0)
        loss1, per1 = data_loss(torch.as_tensor(out, device=dev), targets(out))
    for a, tm in per1.items():
        for k, x in tm.items():
            diag[f"after_{a}_{k}"] = np.float32(x)
    disp = np.linalg.norm(out - verts, axis=1) * 1000
    print("[nose_contour] görünüm hataları (önce → sonra): " + "; ".join(
        f"{a} " + ", ".join(f"{k} {per0.get(a, {}).get(k, float('nan')):.2f}→{x:.2f}" for k, x in tm.items())
        for a, tm in per1.items()))

    reason = 0
    if not np.isfinite(out).all():
        reason = 1
    elif disp[tip_i] > MAX_TIP_MM or disp.max() > MAX_MOVE_MM:
        reason = 2
    elif float(loss_same) > NO_GAIN_RATIO * float(loss0):
        reason = 3                                   # bütün görünümlerin toplam hatası azalmadı
    if reason:
        print(f"[nose_contour] güvenlik freni ({reason}): burun değiştirilmedi")
        out = verts.copy()
    return {"verts": out, "nose_region": region, "nose_max_mm": np.float32(disp.max()),
            "nose_mean_mm": np.float32(disp[region].mean()), "nose_brake": np.int8(reason),
            "nose_tip_mm": np.float32(disp[tip_i]), "nose_profiles": np.int8(len(prof)),
            "nose_extras": np.int8(len(xtra)), "nose_loss_before": np.float32(loss0),
            "nose_loss_after": np.float32(loss_same), **diag}
