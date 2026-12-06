"""Adım 2b: yüz çevresini (yanak, çene hattı, çene, çene altı) fotoğraftaki kenara oturtma. Sahibi: A.

Neden: MediaPipe→FLAME eşlemesi yalnız iç yüz noktalarını içerir (kaş, göz, burun, dudak); yüz ovali
yok. Bu yüzden oturtmada çene ve yanak hattı fotoğrafa hiç bakmaz, ortalama yüzden gelir.

Yöntem: burun konturundaki siluet fikri, ama köşeleri tek tek değil FLAME şekil katsayılarını (betas)
oynatarak → sonuç her zaman gerçekçi bir insan kafası. Her görünümde (ön dahil) yüz bölgesindeki
model dış çizgisi, normal boyunca en güçlü fotoğraf kenarına çekilir; landmark terimi iç yüzü yerinde
tutar. Kameralar oturtmadaki gibi sabit. Saç (kaş üstü), kulak ve alt boyun dışarıda.

Saç örtüsü: yüzün kenarını saç örtüyorsa fotoğraftaki en güçlü kenar ten–saç sınırıdır ve gerçek yüz
kenarının İÇİNDEDİR (yanaklar/çene içeri çekilir, yüz ovalleşir). Her hedefin iki yanı sınıflanır
(kişi maskesi + ten rengi, core/profile.py): içi ten değilse hedef atılır (saç teli/kıyafet kenarı);
dışı saç/kıyafetse (arka plan da ten de değil) hedef TEK YÖNLÜdür: model yalnız dışarı itilebilir,
içeri çekilmez (gerçek yüz en az orada). Arka plan düz değilse ya da ten rengi bilinmiyorsa eski davranış.

Çene noktaları: 105'lik MediaPipe→FLAME eşlemesinde çene yok; ön görünümde çenenin altı dış hatta da düşmez
(boyuna yumuşak geçer). Bu yüzden çene boyu ortalama yüzden geliyordu: kısa yüzlü kişide model çenesi
fotoğraftakinden %5–8 (yüz boyuna oranla) aşağıda. MediaPipe'ın çene ucu ve iki yanındaki 6 nokta FLAME
köşelerine eşlendi (MediaPipe'ın standart yüz modeli FLAME şablonuna 105 noktayla hizalanıp en yakın köşe,
sonra kenarı güvenilir görünümlerde ince ayar) ve landmark terimine eklendi. Çene hattının yanları
eklenmedi: görünüme göre kayıyorlar (sabit köşeye karşılık gelmiyor).

Güvenlik freni: siluet hatası azalmazsa ya da landmark hatası belirgin artarsa oturtma çıktısı aynen döner.

Son olarak boyun açısı: FLAME boynu nötr duruşta; fotoğraftaki kişi başını boyuna göre farklı tutunca
(test: ~+20°) gırtlak öne taşar, çene–boyun açısı kaybolur. Çapraz fotoğraflarda boyun önü ölçülüp
alt boyun FLAME'in kendi LBS ağırlıklarıyla boyun eklemi etrafında döndürülür (neck_pitch_from_photos).
Ölçülemezse (ön tek fotoğraf, karışık arka plan) açı 0.

Dönüş: {"verts", "betas", "expr", "face_brake", "face_sil_before_<ad>", "face_sil_after_<ad>",
        "face_lmk_before", "face_lmk_after", "neck_deg", "neck_deg_<ad>"}
"""
from __future__ import annotations

import numpy as np
import torch

from core import nose_contour as nc
from core.fit import _embedding, _vertex_normals, project

N_BETAS = 100
W_BETAS = 1e-1        # fit.py ile aynı
W_EXPR = 2e-2
W_LMK = 1.0
W_SIL = 1.0
HUBER = 1.0           # yüz boyutunun %1'i (~6 px) üstü hatalar doğrusal → yanlış kenar etkisi sınırlı
SEARCH = (-90, 40)    # px, REF_SPAN_PX boyutlu yüz için (− içeri, + dışarı); çene altı ~80 px içeride olabiliyor
ROUNDS = 5
ITERS_PER_ROUND = 60
LR = 2e-2
NO_GAIN_RATIO = 0.95
MAX_LMK_RISE_PX = 1.5
OCC_PROBE = 6.0       # px (REF_SPAN_PX ölçeğinde): kenarın bu kadar içi/dışı sınıflanır
OCCLUSION = True      # saç örtüsü kuralı (yukarıda)
from core.fit import CHIN_MAP   # noqa: E402  (MediaPipe → FLAME köşesi, açıklama fit.py'de)
W_CHIN = 6.0
NECK_PITCH = False             # boyun açısı düzeltmesi kapalı: arayüzde boyun daha kötü göründü (5 Ara)
NECK_ROWS = (0.05, 0.18)      # çene altı tarama satırları (yüz boyutuna oranla); yaka genelde daha aşağıda
NECK_WALL_DIST = 18.0          # Lab uzaklığı: bundan fazlası "duvar değil"
NECK_WALL_SPREAD = 15.0        # tarama başı bundan dağınıksa duvar düz değil → satır atlanır
NECK_SWEEP = np.arange(-10.0, 32.5, 2.5)
NECK_MIN_DEG, NECK_MAX_DEG = -10.0, 25.0


def face_mask(v_template: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Şablonda (kanonik poz, m) yüz çevresi köşeleri: kaş altı, kulak önü, üst boyun."""
    x, y, z = v_template.T
    head = lab == np.bincount(lab).argmax()
    m = head & (y < 0.05) & (y > -0.15)
    m &= np.where(y > -0.05, z > -0.03, z > -0.06)       # kulak hizasında kulak önü; altında çene köşesi (ense = saç, dışarıda)
    return m


def _view_classes(rgb, skin):
    """(kişi maskesi ya da None, ten maskesi) — tam çözünürlük, uint8."""
    from core import profile as pf

    fg = pf.foreground_mask(rgb)
    if fg is None or skin is None:
        return None, None
    sk = pf.skin_mask(rgb, fg, skin)
    return fg, sk


def _occlusion(tgt, nrm, c):
    """Hedef başına (tut, tek_yönlü). Sınıflama yoksa hepsi tutulur, iki yönlü."""
    n = len(tgt)
    if c.get("fg") is None:
        return np.ones(n, bool), np.zeros(n, bool)
    d = OCC_PROBE * c["px"]
    inside = nc._sample(c["sk"], tgt - d * nrm) > 0
    out = tgt + d * nrm
    out_fg = nc._sample(c["fg"], out) > 0
    out_sk = nc._sample(c["sk"], out) > 0
    return inside, out_fg & ~out_sk


def refine(fitted: dict, lms: dict, inputs: dict, flame, device: str = "cuda") -> dict:
    import cv2
    from core.landmarks import load_rgb
    from core import profile as pf

    skin = pf.skin_lab(inputs, lms) if OCCLUSION else None

    dev = flame.device
    faces = flame.faces
    views = [k[4:] for k in fitted if k.startswith("cam_") and f"{k[4:]}_pts" in lms and k[4:] in inputs]
    verts0 = np.asarray(fitted["verts"], np.float32)
    if not views:
        return {"verts": verts0}

    lab = nc._components(len(verts0), faces)
    head_faces = faces[lab[faces[:, 0]] == np.bincount(lab).argmax()]
    pairs = nc._edge_pairs(faces)
    region = face_mask(flame.v_template.cpu().numpy(), lab)

    emb = _embedding(flame)
    vidx = torch.as_tensor(emb.vert_idx, device=dev)
    bary = torch.as_tensor(emb.bary, device=dev, dtype=torch.float32)
    vn = _vertex_normals(verts0, faces)
    lmk_n = (vn[emb.vert_idx] * emb.bary[..., None]).sum(1)
    lmk_n /= np.linalg.norm(lmk_n, axis=1, keepdims=True) + 1e-12

    chin_v = np.array(list(CHIN_MAP.values()))
    chin_t = torch.as_tensor(chin_v, device=dev)
    cams = {}
    for a in views:
        Rt = fitted[f"cam_{a}"].astype(np.float32)
        h, w = (float(x) for x in lms[f"{a}_hw"])
        pts = lms[f"{a}_pts"]
        span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        px = float(np.clip(span / nc.REF_SPAN_PX, 0.25, 4.0))
        rgb = load_rgb(inputs[a])[0]
        fgm, skm = _view_classes(rgb, skin)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), max(0.8, 2 * px))
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        # Landmark görünürlüğü (oturtmadaki gibi: kameraya bakan noktalar)
        l3 = (verts0[emb.vert_idx] * emb.bary[..., None]).sum(1)
        pc = l3 @ Rt[:, :3].T + Rt[:, 3]
        cos = ((lmk_n @ Rt[:, :3].T) * (-pc / np.linalg.norm(pc, axis=1, keepdims=True))).sum(1)
        cpc = verts0[chin_v] @ Rt[:, :3].T + Rt[:, 3]
        ccos = ((vn[chin_v] @ Rt[:, :3].T) * (-cpc / np.linalg.norm(cpc, axis=1, keepdims=True))).sum(1)
        cams[a] = dict(Rt=Rt, R=torch.as_tensor(Rt[:, :3], device=dev), t=torch.as_tensor(Rt[:, 3], device=dev),
                       f=float(fitted[f"f_{a}"]), w=w, h=h, scale=100.0 / span, px=px, gx=gx, gy=gy,
                       smin=float(np.percentile(np.hypot(gx, gy), 90)),
                       target=torch.as_tensor(pts[emb.mp_idx], device=dev, dtype=torch.float32),
                       lw=torch.as_tensor(np.clip((cos - 0.05) / 0.3, 0, 1), device=dev, dtype=torch.float32),
                       fg=fgm, sk=skm,
                       ctarget=torch.as_tensor(pts[list(CHIN_MAP)], device=dev, dtype=torch.float32),
                       cw=torch.as_tensor(np.clip((ccos - 0.05) / 0.3, 0, 1), device=dev, dtype=torch.float32))

    b0 = np.zeros(N_BETAS, np.float32)
    nb = min(N_BETAS, len(fitted["betas"]))
    b0[:nb] = fitted["betas"][:nb]
    betas = torch.tensor(b0, device=dev, requires_grad=True)
    expr = torch.tensor(np.asarray(fitted["expr"], np.float32), device=dev, requires_grad=True)

    def lmk_loss(v):
        p = (v[vidx] * bary[..., None]).sum(1)
        tot = 0.0
        for c in cams.values():
            uv, _ = project(p, c["R"], c["t"], c["f"], c["w"] / 2, c["h"] / 2)
            r2 = ((uv - c["target"]) * c["scale"]).pow(2).sum(-1)
            tot = tot + (c["lw"] * r2).sum() / c["lw"].sum()
        return tot

    def chin_loss(v):
        tot = 0.0
        for c in cams.values():
            if float(c["cw"].sum()) <= 0:
                continue
            uv, _ = project(v[chin_t], c["R"], c["t"], c["f"], c["w"] / 2, c["h"] / 2)
            r2 = ((uv - c["ctarget"]) * c["scale"]).pow(2).sum(-1)
            tot = tot + (c["cw"] * r2).sum() / c["cw"].sum()
        return tot

    @torch.no_grad()
    def chin_px(v):
        e = []
        for c in cams.values():
            if float(c["cw"].sum()) <= 0:
                continue
            uv, _ = project(v[chin_t], c["R"], c["t"], c["f"], c["w"] / 2, c["h"] / 2)
            e.append(float(((uv - c["ctarget"]).norm(dim=-1) * c["cw"]).sum() / c["cw"].sum()))
        return float(np.mean(e)) if e else 0.0

    @torch.no_grad()
    def lmk_px(v):
        p = (v[vidx] * bary[..., None]).sum(1)
        e = []
        for c in cams.values():
            uv, _ = project(p, c["R"], c["t"], c["f"], c["w"] / 2, c["h"] / 2)
            e.append(float(((uv - c["target"]).norm(dim=-1) * c["lw"]).sum() / c["lw"].sum()))
        return float(np.mean(e))

    def targets(vnp):
        out = {}
        for a, c in cams.items():
            r = nc.edge_targets(vnp, head_faces, faces, pairs, region, c, SEARCH)
            if r is None:
                continue
            keep, one = _occlusion(r[4], r[3], c)
            r = tuple(x[keep] for x in r) + (one[keep],)
            if len(r[0]) >= 10:
                out[a] = r
        return out

    def sil_err(vnp, tg):
        res = {}
        for a, (ia, ib, t, nrm, tgt, one) in tg.items():
            c = cams[a]
            p = vnp[ia] * (1 - t[:, None]) + vnp[ib] * t[:, None]
            uv, _ = nc._project_np(p, c["Rt"], c["f"], c["w"], c["h"])
            d = ((uv - tgt) * nrm).sum(1)
            d = np.where(one & (d > 0), 0.0, d)              # tek yönlü: modelin dışarıda olması hata değil
            res[a] = float(np.median(np.abs(d)))
        return res

    diag = {}
    with torch.no_grad():
        diag["face_lmk_before"] = lmk_px(torch.as_tensor(verts0, device=dev))
        diag["face_chin_before"] = chin_px(torch.as_tensor(verts0, device=dev))
    opt = torch.optim.Adam([{"params": [betas], "lr": LR}, {"params": [expr], "lr": LR / 2}])
    tg0 = None
    for rnd in range(ROUNDS):
        with torch.no_grad():
            vcur = flame.vertices(betas, expr).cpu().numpy()
        tg = targets(vcur)                     # boş olabilir: çene ve iç yüz noktaları yine çalışır
        if rnd == 0:
            tg0 = tg
            for a, e in sil_err(vcur, tg).items():
                diag[f"face_sil_before_{a}"] = np.float32(e)
        tg_t = {a: tuple(torch.as_tensor(x, device=dev) for x in r) for a, r in tg.items()}
        for _ in range(ITERS_PER_ROUND):
            opt.zero_grad()
            v = flame.vertices(betas, expr)
            loss = W_LMK * lmk_loss(v) + W_CHIN * chin_loss(v)
            for a, (ia, ib, tt, nrm, tgt, one) in tg_t.items():
                c = cams[a]
                p = v[ia] * (1 - tt[:, None]) + v[ib] * tt[:, None]
                uv, _ = project(p, c["R"], c["t"], c["f"], c["w"] / 2, c["h"] / 2)
                d = ((uv - tgt) * nrm).sum(-1) * c["scale"]
                d = torch.where(one & (d > 0), torch.zeros_like(d), d)
                loss = loss + W_SIL * torch.nn.functional.huber_loss(d, torch.zeros_like(d), delta=HUBER)
            loss = loss + W_BETAS * betas.pow(2).sum() + W_EXPR * expr.pow(2).sum()
            loss.backward()
            opt.step()

    with torch.no_grad():
        v = flame.vertices(betas, expr)
        diag["face_lmk_after"] = lmk_px(v)
        diag["face_chin_after"] = chin_px(v)
        out = v.cpu().numpy()
    tg1 = targets(out)
    for a, e in sil_err(out, tg1).items():
        diag[f"face_sil_after_{a}"] = np.float32(e)

    before = [float(diag[k]) for k in diag if k.startswith("face_sil_before_")]
    after = [float(diag[k]) for k in diag if k.startswith("face_sil_after_")]
    reason = 0
    if not np.isfinite(out).all():
        reason = 1
    elif diag["face_lmk_after"] > diag["face_lmk_before"] + MAX_LMK_RISE_PX:
        reason = 2                                   # iç yüz noktalarından uzaklaştı
    elif not (bool(before) and bool(after) and np.mean(after) <= NO_GAIN_RATIO * np.mean(before)) and not (
            diag["face_chin_after"] <= NO_GAIN_RATIO * diag["face_chin_before"]):
        reason = 3                                   # ne kenara ne çene noktalarına yaklaşabildi
    if reason:
        print(f"[face_contour] güvenlik freni ({reason}): yüz değiştirilmedi")
        res = {"verts": verts0, "betas": fitted["betas"], "expr": fitted["expr"], "face_brake": np.int8(reason)}
    else:
        disp = np.linalg.norm(out - verts0, axis=1)[region] * 1000
        res = {"verts": out, "betas": betas.detach().cpu().numpy(), "expr": expr.detach().cpu().numpy(),
               "face_brake": np.int8(0), "face_max_mm": np.float32(disp.max()), "face_mean_mm": np.float32(disp.mean())}

    # Boyun açısı: kafa–boyun duruşu fotoğraftaki gibi (gırtlak öne taşmasın, çene–boyun açısı belirgin olsun)
    deg, per_view = 0.0, {}
    if NECK_PITCH:
        deg, per_view = neck_pitch_from_photos(res["verts"], fitted, lms, inputs, faces, lab)
        res["verts"] = apply_neck_pitch(res["verts"], deg)
    res["neck_deg"] = np.float32(deg)
    res.update({f"neck_deg_{a}": np.float32(d) for a, d in per_view.items()})
    return {**res, **{k: np.float32(x) for k, x in diag.items()}}


def _flame_lbs():
    if "lbs" not in _NECK_CACHE:
        from app import config
        d = np.load(config.FLAME_NPZ)
        _NECK_CACHE["lbs"] = (d["weights"][:, 0].astype(np.float32), d["J_regressor"].astype(np.float32))
    return _NECK_CACHE["lbs"]


_NECK_CACHE: dict = {}


def apply_neck_pitch(verts, deg: float) -> np.ndarray:
    """Alt boynu (FLAME kök eklemine bağlı köşeler) boyun eklemi etrafında X ekseninde döndürür.

    + açı: alt boyun geriye gider (= baş boyuna göre yukarı kalkık); FLAME LBS ağırlıklarıyla yumuşak geçiş.
    """
    verts = np.asarray(verts, np.float32)
    if abs(deg) < 1e-3:
        return verts
    w0, JR = _flame_lbs()
    j = JR[1] @ verts
    a = np.radians(deg)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]], np.float32)
    rel = verts - j
    return (verts + w0[:, None] * (rel @ R.T - rel)).astype(np.float32)


def neck_pitch_from_photos(verts, fitted, lms, inputs, faces, lab):
    """Çapraz fotoğraflarda boyun önünün yerini ölçüp boyun açısını bulur.

    Çenenin biraz altındaki satırlarda duvar tarafından içeri taranır: rengi duvardan ayrılan ilk
    nokta gerçek boyun önü. Model maskesinin aynı satırdaki ön kenarı ile fark açıya göre neredeyse
    doğrusal → sıfır geçişi aranır. Duvar düz değilse (karışık arka plan) o görünüm atlanır.
    Dönüş: (açı, {görünüm: açı}); ölçülemezse 0.
    """
    import cv2
    from core.landmarks import load_rgb

    head_faces = faces[lab[faces[:, 0]] == np.bincount(lab).argmax()]
    per_view = {}
    for a in inputs:
        if f"cam_{a}" not in fitted or f"{a}_pts" not in lms or abs(float(lms[f"{a}_yaw"])) < nc.SIL_MIN_YAW:
            continue
        rgb = load_rgb(inputs[a])[0]
        h, w = rgb.shape[:2]
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        pts = lms[f"{a}_pts"]
        span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        chin = pts[152]
        side = 1 if pts[1, 0] > pts[:, 0].mean() else -1          # yüzün baktığı yön (görüntüde)
        rows = np.arange(int(chin[1] + NECK_ROWS[0] * span), int(chin[1] + NECK_ROWS[1] * span), 3)
        rows = rows[(rows >= 0) & (rows < h)]
        xs = np.clip(np.arange(int(chin[0] + side * 0.45 * span), int(chin[0] - side * 0.3 * span), -side), 0, w - 1)
        real = np.full(len(rows), np.nan)
        for i, r in enumerate(rows):
            line = img[r, xs]
            ref = np.median(line[:15], 0)
            if np.abs(line[:15] - ref).max() > NECK_WALL_SPREAD:
                continue                                       # başlangıç düz duvar değil
            off = np.linalg.norm(line - ref, axis=1) > NECK_WALL_DIST
            run = np.convolve(off, np.ones(5), "same") >= 5     # 5 piksel üst üste duvar değil
            k = np.where(off & run)[0]
            if len(k):
                real[i] = xs[k[0]]
        if np.isfinite(real).mean() < 0.6:
            continue
        Rt, f = fitted[f"cam_{a}"], float(fitted[f"f_{a}"])
        errs = []
        for deg in NECK_SWEEP:
            uv, _ = nc._project_np(apply_neck_pitch(verts, deg), Rt, f, w, h)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, list(np.round(uv[head_faces]).astype(np.int32)), 1)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            m = cv2.drawContours(np.zeros_like(m), cs, -1, 1, -1)
            mod = np.array([xs[np.argmax(m[r, xs] > 0)] if m[r, xs].any() else np.nan for r in rows])
            errs.append(np.nanmedian((mod - real) * side))     # + → model boynu duvara taşıyor
        errs = np.array(errs)
        cross = np.where((errs[:-1] > 0) & (errs[1:] <= 0))[0]
        if not len(cross):
            continue
        i = cross[0]
        t = errs[i] / (errs[i] - errs[i + 1])
        per_view[a] = float(NECK_SWEEP[i] + t * (NECK_SWEEP[i + 1] - NECK_SWEEP[i]))
    if not per_view:
        return 0.0, per_view
    return float(np.clip(np.mean(list(per_view.values())), NECK_MIN_DEG, NECK_MAX_DEG)), per_view
