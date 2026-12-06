"""Adım 2c: ±90° profil fotoğraflarının kamerası. Sahibi: C.

Neden: MediaPipe tam profilde yüz bulamaz → fit bu fotoğrafların kamerasını hesaplayamaz, profil atlanırdı.
Oysa burnun profil çizgisi (sırt, uç, kolumella açısı) en net profil fotoğrafında görünür.

Yöntem:
  1. Düz arka plandan kişi maskesi (kenar bantlarının rengi; arka plan düz değilse profil kullanılmaz).
  2. Fotoğraftaki yüz profili: TEN maskesinde (ten rengi ön fotoğrafın yanak/alın yamalarından) her satırda
     yüzün baktığı yöndeki en uç piksel. Kişi maskesinin kendisi kullanılmaz: dudak/çene önüne sarkan saç
     telleri ve kıyafet kamerayı yanlış yere oturtuyordu.
  3. Modelin orta çizgisi profil görünümde yüz profiline denk gelir. Kamera (sapma, eğim, yuvarlanma, konum)
     bu noktaları fotoğraftaki profil çizgisine en yakın yapacak şekilde aranır (uzaklık dönüşümü +
     Nelder–Mead, kırpılmış ortalama). İki aşama:
       a) burun DAHİL bütün profil: burun profildeki en ayırt edici şekil, kamerayı doğru yere kilitler
          (yalnız alın/dudak/çene ile uzun boyun–tişört çizgisine de "iyi" oturabiliyordu);
       b) burun HARİÇ küçük ince ayar: burun bir sonraki adımın hedefi, farkı kameraya gizlenmesin.
     Uzaklık ve eğim aynı taraftaki çapraz kameradan çok uzaklaşamaz (aynı çekim, ceza terimi).
     İki yüz yönü de denenir (yanlış alana yüklenmiş profil de bulunur).
  4. Sonuç güvenilir değilse (hata yüz boyunun %PROFILE_MAX_ERR'inden büyük) profil kullanılmaz.

Dönüş: {"cam_<ad>": (3, 4), "f_<ad>": f, "span_<ad>": yüz boyu px, "hw_<ad>": (2,), "perr_<ad>": hata px,
        "pyaw_<ad>": derece, "tmask_<ad>": (≤WORK_PX) uint8 siluet hedef maskesi} — bulunamayan profil için
        anahtar yok. Hedef maske = kişi maskesi ∩ tenin TARGET_NEAR_MM çevresi: saç telleri hedef olmaz,
        burnun gölgeli alt kenarı (kolumella) kalır. nose_contour.refine(profiles=...) bunu kullanır.
"""
from __future__ import annotations

import math

import numpy as np

PROFILE_VIEWS = ("right90", "left90")
EXPECTED_YAW = {"right90": -90.0, "left90": 90.0}
WORK_PX = 1024          # maske bu boyuta küçültülmüş görüntüde çıkarılır
BG_BAND = 0.04          # kenar bandı (görüntü boyutuna oran): arka plan örneği
BG_SPREAD_MAX = 18.0    # Lab: kenar bandı bundan dağınıksa arka plan düz değil → profil kullanılmaz
FG_DIST_MIN = 16.0      # Lab: arka plandan en az bu kadar farklı piksel kişi sayılır
OPEN_PX = 7             # maske temizliği (WORK_PX ölçeğinde): bundan ince saç telleri silinir
SKIN_AB = 18.0          # Lab a,b: tenden en çok bu kadar farklı
SKIN_L_DOWN = 35.0      # Lab L: tenden en çok bu kadar koyu (gölge payı); saç genelde çok daha koyu
SKIN_L_DOWN_PROFILE = 60  # profil fotoğrafında parlaklık payı: yüzün gölge yanı ön yanaktan ~40 koyu olabiliyor
                          # (35'te yalnız boyun ten sayılıp profil çizgisi boyundan çıkıyordu); renk tonu duvar/saçı eler
NOT_PROFILE_YAW = 25.0
# Profil kamerasının uzaklığı / aynı yandaki çapraz kameranınki (aynı çekim: ~0,85–1,17 ölçüldü). Dışındaki
# eşleşme yanlış yere kilitlenmiştir (ör. modelin yüzü boyuna oturmuş: 1,49 → burun büyüyüp sarkıyordu).
DIST_OK = (0.75, 1.3)
TIP_TOL_MM = 15.0
SHADOW_AB = 10.0          # hedef maske: renk tonu arka plana bu kadar yakın (Lab a,b) ...
SHADOW_L = 70.0           # ... ve arka plandan en çok bu kadar koyu piksel duvar gölgesidir         # modelin burun ucu ile profil çizgisinin en öndeki noktası arasında izin verilen uzaklık   # MediaPipe sapması bunun altındaysa fotoğraf önden çekilmiştir
TARGET_NEAR_MM = 4.0    # hedef maske: tene bu kadar yakın kişi pikselleri
TRIM = 0.75             # en iyi %75 nokta (saç perçemi, sakal gibi aykırılar dışarıda)
PROFILE_MAX_ERR = 0.02  # kabul: kırpılmış ortalama hata ≤ yüz boyunun %2'si
PRIOR_DIST = 0.25       # uzaklık çapraz kameradan log ölçekte bu kadar sapınca ceza = 1 birim
PRIOR_PITCH = math.radians(15.0)   # eğim/yuvarlanma çapraz kameradan bu kadar sapınca ceza = 1 birim
PRIOR_YAW = math.radians(20.0)     # sapma ±90°'den bu kadar sapınca ceza = 1 birim
PRIOR_W = 0.005         # ceza ağırlığı (yüz boyuna oranla hata cinsinden)
YAW_OK = (70.0, 110.0)  # kabul edilen |sapma| aralığı
SWAP_GAIN = 0.7         # yüklenen alanın tersi yön ancak hatası bunun katından küçükse seçilir
NOSE_GAP_MM = 3.0       # burun bandının üst/alt kenarından bu kadar pay
FOREHEAD_MM = 15.0      # burun kökünün bu kadar üstüne kadar (alın çoğu zaman perçemle örtülü)
CHIN_MM = 60.0          # burun altının bu kadar altına kadar (çene ucu)
HEAD_IN_FG_MIN = 0.85   # kabul: modelin kafa izdüşümünün en az bu kadarı fotoğraftaki kişinin içinde olmalı
                        # (sakallı adam, 2026-12-06: en büyük ten parçası boyun+kulaktı, kafa boyuna oturdu)
PART_MIN = 0.15         # ten parçaları birleşimi: en büyüğün bu oranından büyük parçalar
_DEBUG = False


def _rot(yaw, pitch, roll):
    """R = Rz(roll) · Rx(pitch) · Ry(yaw); fit'teki Rodrigues kameralarıyla aynı dünya (FLAME, yüz +Z)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cx, sx = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def _euler(R):
    """_rot'un tersi (yaw, pitch, roll)."""
    pitch = math.asin(max(-1.0, min(1.0, R[2, 1])))
    yaw = math.atan2(-R[2, 0], R[2, 2])
    roll = math.atan2(-R[0, 1], R[1, 1])
    return yaw, pitch, roll


def foreground_mask(rgb):
    """Düz arka planda kişi maskesi (uint8 0/1, rgb boyutunda) ya da None (arka plan düz değil)."""
    import cv2

    h, w = rgb.shape[:2]
    k = WORK_PX / max(h, w)
    small = cv2.resize(rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    sh, sw = lab.shape[:2]
    b = max(4, round(BG_BAND * max(sh, sw)))
    band = np.concatenate([lab[:b].reshape(-1, 3), lab[: sh // 2, :b].reshape(-1, 3), lab[: sh // 2, -b:].reshape(-1, 3)])
    bg = np.median(band, 0)
    spread = float(np.percentile(np.linalg.norm(band - bg, axis=1), 90))
    if spread > BG_SPREAD_MAX:
        return None
    d = np.linalg.norm(lab - bg, axis=2)
    fg = (d > max(FG_DIST_MIN, 2.5 * spread)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # İnce saç telleri (yüzün önüne sarkan) kişi sayılmasın: açma (aşındır + genişlet) telleri siler,
    # burun gibi geniş şekilleri korur. 1024 px'de 7 px ≈ yüz boyunun %4'ü
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_PX, OPEN_PX))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = (lab_cc == big).astype(np.uint8)
    cs, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    fg = cv2.drawContours(np.zeros_like(fg), cs, -1, 1, -1)              # delikleri doldur
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)


def _profile_curve(mask, direction):
    """Her satırda yüzün baktığı yöndeki en uç piksel → (N, 2) (x, y); direction −1 sol, +1 sağ."""
    rows = np.where(mask.any(1))[0]
    m = mask[rows]
    if direction < 0:
        xs = m.argmax(1)
    else:
        xs = m.shape[1] - 1 - m[:, ::-1].argmax(1)
    return np.stack([xs, rows], 1).astype(np.float32)


def skin_lab(inputs: dict, lms: dict | None):
    """Ön fotoğrafta yanak/alın yamalarının ortanca Lab rengi (yoksa None)."""
    import cv2

    from core.landmarks import load_rgb

    if lms is None or "front" not in inputs or "front_pts" not in lms:
        return None
    rgb = load_rgb(inputs["front"])[0]
    pts = np.asarray(lms["front_pts"])
    span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    r = max(2, int(span * 0.02))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    patches = []
    for i in (50, 280, 101, 330, 151, 9):          # iki yanak, iki elmacık, alın, kaş arası
        x, y = np.round(pts[i]).astype(int)
        patches.append(lab[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3))
    return np.median(np.concatenate(patches), 0)


def skin_mask(rgb, fg, skin, l_down=None, parts=False):
    """Kişi maskesi içinde ten rengindeki pikseller (yüzün önüne sarkan ince saç telleri ten sayılmaz,
    tellerin kestiği yerler kapatma ile birleşir). En büyük parça; yoksa None.
    parts=True: en büyüğün PART_MIN'inden büyük bütün parçaların birleşimi (sakal yüz tenini boyundan ayırınca
    yüz parçası küçük kalır, en büyük parça boyun olur)."""
    import cv2

    h, w = rgb.shape[:2]
    k = WORK_PX / max(h, w)
    sz = (max(1, round(w * k)), max(1, round(h * k)))
    lab = cv2.cvtColor(cv2.resize(rgb, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)
    f = cv2.resize(fg, sz, interpolation=cv2.INTER_NEAREST).astype(bool)
    ok = f & (np.linalg.norm(lab[..., 1:] - skin[1:], axis=2) < SKIN_AB) & (lab[..., 0] > skin[0] - (l_down or SKIN_L_DOWN))
    m = ok.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    area = st[1:, cv2.CC_STAT_AREA]
    if parts:
        keep = 1 + np.where(area >= PART_MIN * area.max())[0]
        m = np.isin(cc, keep).astype(np.uint8)
    else:
        m = (cc == 1 + int(np.argmax(area))).astype(np.uint8)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)


def _head_in_fg(p, head_tris, f, w, h, fg):
    """Modelin kafa izdüşümünün fotoğraftaki kişi maskesi içinde kalan oranı (fg yoksa 1)."""
    import cv2

    if fg is None:
        return 1.0
    k = WORK_PX / max(h, w)
    sz = (max(1, round(w * k)), max(1, round(h * k)))
    R = _rot(*p[:3])
    pc = head_tris.reshape(-1, 3) @ R.T + p[3:6]
    z = np.maximum(-pc[:, 2], 1e-3)
    uv = np.stack([w / 2 + f * pc[:, 0] / z, h / 2 - f * pc[:, 1] / z], 1) * k
    m = np.zeros((sz[1], sz[0]), np.uint8)
    cv2.fillPoly(m, list(np.round(uv.reshape(-1, 3, 2)).astype(np.int32)), 1)
    n = int(m.sum())
    if n == 0:
        return 0.0
    g = cv2.resize(fg, sz, interpolation=cv2.INTER_NEAREST)
    return float((m & g).sum()) / n


def _target_mask(fg, smask, px_per_m, rgb=None, busy=False):
    """Burun silueti için hedef maske (WORK_PX ölçeğinde, uint8).

    Kişi maskesinin tene yakın kısmı (dudak, burun deliği gibi ten rengi olmayan parçalar da girsin).
    Duvara düşen gölge kişi maskesine girer ve burun ucuna yapışıktır: renk tonu arka planınki gibi (renksiz)
    ve koyu olmayan pikseller alınmaz (gölge burnu uzatıyordu). Arka plan düz değilse kişi maskesi yok:
    hedef doğrudan ten maskesi (yoksa 4 mm genişletme burnu sistematik büyütürdü)."""
    import cv2

    h, w = fg.shape
    k = WORK_PX / max(h, w)
    sz = (max(1, round(w * k)), max(1, round(h * k)))
    f = cv2.resize(fg, sz, interpolation=cv2.INTER_NEAREST)
    if smask is None:
        return f
    sm = cv2.resize(smask, sz, interpolation=cv2.INTER_NEAREST)
    if busy:
        return cv2.morphologyEx(sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.uint8)
    r = max(1, round(TARGET_NEAR_MM / 1000 * px_per_m * k))
    near = cv2.dilate(sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    out = f & near
    if rgb is not None:
        lab = cv2.cvtColor(cv2.resize(rgb, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)
        b = max(4, round(BG_BAND * max(sz)))
        band = np.concatenate([lab[:b].reshape(-1, 3), lab[: sz[1] // 2, :b].reshape(-1, 3), lab[: sz[1] // 2, -b:].reshape(-1, 3)])
        bg = np.median(band, 0)
        shadow = (np.linalg.norm(lab[..., 1:] - bg[1:], axis=2) < SHADOW_AB) & (lab[..., 0] > bg[0] - SHADOW_L) & (sm == 0)
        out = out & ~shadow
    return out.astype(np.uint8)


def _tip_rows(curve, direction, win_px, k=3):
    """Profil çizgisinde en çok öne çıkan k nokta (burun ucu adayları): x − komşu pencerelerin ortalaması."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    x = curve[:, 0] * direction
    x = uniform_filter1d(x, 5)
    n, wi = len(x), max(3, int(win_px))
    idx = np.arange(n)
    up = x[np.clip(idx - wi, 0, n - 1)]
    dn = x[np.clip(idx + wi, 0, n - 1)]
    prom = x - 0.5 * (up + dn)
    peak = (prom == maximum_filter1d(prom, wi)) & (prom > 0)
    cand = np.where(peak)[0]
    cand = cand[np.argsort(-prom[cand])][:k]
    return curve[cand]


def _midline_points(verts, head):
    """Modelin orta çizgisi (burun hariç) ve burun bandı: (pts (K, 3), tip, nose_lo_y, nose_hi_y)."""
    v = verts[head]
    tip = v[np.argmax(v[:, 2])]
    mid = v[np.abs(v[:, 0] - tip[0]) < 0.004]
    # y'ye göre 1 mm'lik dilimlerde en öndeki nokta = profil çizgisi
    yb = np.round((mid[:, 1] - tip[1]) * 1000).astype(int)
    prof = {}
    for p, b in zip(mid, yb):
        if b not in prof or p[2] > prof[b][2]:
            prof[b] = p
    keys = np.array(sorted(prof))
    P = np.array([prof[k] for k in keys])
    # burun kökü (nasion): uç üstünde 15–45 mm arası en geride; burun altı (subnasale): uç altında 3–22 mm en geride
    # (daha geniş aralıkta üst dudak çukurunu buluyordu)
    up = (keys >= 15) & (keys <= 45)
    lo = (keys <= -3) & (keys >= -22)
    nasion = keys[up][np.argmin(P[up, 2])] if up.any() else 30
    subn = keys[lo][np.argmin(P[lo, 2])] if lo.any() else -15
    span = (keys < nasion + FOREHEAD_MM) & (keys > subn - CHIN_MM)
    keep = span & ((keys > nasion + NOSE_GAP_MM) | (keys < subn - NOSE_GAP_MM))
    return P[keep], tip, P[span], keys, (subn, nasion)


def _cost(params, pts3, dt, f, w, h, span, prior=None):
    yaw, pitch, roll, tx, ty, tz = params
    pen = 0.0
    if prior is not None:                                   # (tip, d0, pitch0, roll0, yaw0)
        tip, d0, p0, r0, y0 = prior
        dz = -float((_rot(yaw, pitch, roll) @ tip)[2] + tz)
        if dz <= 0.05:
            return 1e9
        pen = PRIOR_W * ((math.log(dz / d0) / PRIOR_DIST) ** 2 + ((pitch - p0) / PRIOR_PITCH) ** 2
                         + ((roll - r0) / PRIOR_PITCH) ** 2 + ((yaw - y0) / PRIOR_YAW) ** 2)
    R = _rot(yaw, pitch, roll)
    pc = pts3 @ R.T + np.array([tx, ty, tz])
    z = -pc[:, 2]
    if (z < 0.05).any():
        return 1e9
    u = w / 2 + f * pc[:, 0] / z
    v = h / 2 - f * pc[:, 1] / z
    H, W = dt.shape
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    d = dt[vi, ui] + (np.abs(u - ui) > 1) * 1e3 + (np.abs(v - vi) > 1) * 1e3       # görüntü dışı → büyük ceza
    d = np.sort(d)[: max(3, int(len(d) * TRIM))]
    return float(d.mean()) / span + pen


def estimate(verts, faces, fitted: dict, inputs: dict, lms: dict | None = None, all_lms: dict | None = None) -> dict:
    import cv2
    from scipy.optimize import minimize

    from core.landmarks import DEFAULT_F35_MM, load_rgb
    from core.nose_contour import _components

    # Profil fotoğrafı yüz şekline hiç girmez (pipeline). MediaPipe tam profilde de bazen yüz bulur ama açıyı
    # ~35–45° sanır; bu yüzden yalnız açıkça önden çekilmiş (|sapma| < NOT_PROFILE_YAW) fotoğraf atlanır.
    # Yanlış yuvaya konmuş çapraz fotoğrafı kamera aramasının kendi sınamaları (YAW_OK, PROFILE_MAX_ERR) eler.
    al = all_lms or {}
    names = [a for a in PROFILE_VIEWS if a in inputs and not (f"{a}_yaw" in al and abs(float(al[f"{a}_yaw"])) < NOT_PROFILE_YAW)]
    for a in PROFILE_VIEWS:
        if a in inputs and a not in names:
            print(f"[profile] {a}: önden çekilmiş görünüyor (sapma {float(al[f'{a}_yaw']):.0f}°), profil olarak kullanılmadı")
    if not names:
        return {}
    verts = np.asarray(verts, np.float64)
    lab = _components(len(verts), faces)
    head = np.where(lab == np.bincount(lab).argmax())[0]
    pts3, tip, full3, keys, (subn, nasion) = _midline_points(verts, head)
    hset = np.zeros(len(verts), bool)
    hset[head] = True
    head_tris = verts[faces[hset[faces].all(1)][::4]]     # kafa izdüşümü kontrolü için (seyreltilmiş)
    face_len_m = (nasion + FOREHEAD_MM - (subn - CHIN_MM)) / 1000.0      # kullanılan profil çizgisinin boyu

    skin = skin_lab(inputs, lms)
    out = {}
    for a in names:
        rgb, f35 = load_rgb(inputs[a])
        h, w = rgb.shape[:2]
        if not f35 and "f_front" in fitted and lms and "front_hw" in lms:
            f35 = float(fitted["f_front"]) / float(max(lms["front_hw"])) * 36.0   # core/focal tahmini (aynı çekim)
        f = (f35 or DEFAULT_F35_MM) / 36.0 * max(h, w)
        mask = foreground_mask(rgb)
        if mask is None:
            # Arka plan düz değil (koridor vb.): ön plan yerine yalnız ten rengi; yanlış eşleşmeyi aşağıdaki
            # sınamalar (profil hatası, sapma aralığı) eler
            if skin is None:
                print(f"[profile] {a}: arka plan düz değil ve ten rengi yok, profil kullanılmadı")
                continue
            print(f"[profile] {a}: arka plan düz değil, yalnız ten rengiyle deneniyor")
            mask = np.ones((h, w), np.uint8)
            busy = True
        else:
            busy = False
        # Başlangıç uzaklığı/eğimi: aynı taraftaki çapraz kamera (yoksa herhangi biri)
        side45 = a.replace("90", "45")
        ref = f"cam_{side45}" if f"cam_{side45}" in fitted else next((k for k in fitted if k.startswith("cam_")), None)
        if ref is not None:
            Rr = np.asarray(fitted[ref], np.float64)
            _, pitch0, roll0 = _euler(Rr[:, :3])
            d0 = float(np.linalg.norm(Rr[:, 3]))
            # çaprazın fotoğraf boyutu farklı olabilir: uzaklığı odak/boyut oranıyla düzelt
            fr = float(fitted.get(f"f_{side45}", f))
            d0 *= f / fr if fr > 0 else 1.0
        else:
            pitch0 = roll0 = 0.0
            d0 = 0.6
        smask = skin_mask(rgb, mask, skin, SKIN_L_DOWN_PROFILE) if skin is not None else None
        sparts = skin_mask(rgb, mask, skin, SKIN_L_DOWN_PROFILE, parts=True) if skin is not None else None
        # Profil çizgisi adayları: en büyük ten parçası, büyük ten parçalarının birleşimi, kişi silueti (sakal dahil).
        # Her biriyle kamera aranır; kafası kişinin içine düşen (HEAD_IN_FG_MIN) en düşük hatalı sonuç seçilir.
        sources = []
        for nm, m_ in (("ten", smask), ("ten parçaları", sparts), ("kişi", None if busy else mask)):
            if m_ is not None and not any(np.array_equal(m_, x) for _, x in sources):
                sources.append((nm, m_))
        if not sources:
            sources = [("kişi", mask)]
        best = None
        for (src_name, src), direction in [(sc, d) for sc in sources for d in (-1, +1)]:
            curve = _profile_curve(src, direction)
            if len(curve) < 20:
                continue
            img = np.zeros((h, w), np.uint8)
            cv2.polylines(img, [np.round(curve).astype(np.int32)], False, 1, 2)
            dt = cv2.distanceTransform((1 - img).astype(np.uint8), cv2.DIST_L2, 3)
            # yüz baktığı yönde (görüntüde) → modelde sapma işareti: −90 = yüz görüntüde sola
            yaw0 = math.radians(-90.0 if direction < 0 else 90.0)
            span0 = f * face_len_m / d0
            # kaba arama: uzaklık × modelin burun ucunun görüntüdeki yeri. Adaylar: profil çizgisinde en çok
            # öne çıkan noktalar (burun ucu ~2 cm'lik pencerede belirgin) + çizgi boyunca sık ızgara
            ys = curve[:, 1]
            px_per_m = f / d0
            tips = list(_tip_rows(curve, direction, 0.02 * px_per_m))
            tips += [curve[np.argmin(np.abs(ys - vy))] for vy in np.linspace(np.percentile(ys, 5), np.percentile(ys, 75), 30)]
            cands = []
            for dk in (0.8, 0.9, 1.0, 1.1, 1.2):
                dz = d0 * dk
                for row in tips:
                    vy = row[1]
                    R0 = _rot(yaw0, pitch0, roll0)
                    tipc = R0 @ tip
                    tx = (row[0] - w / 2) * dz / f - tipc[0]
                    ty = -(vy - h / 2) * dz / f - tipc[1]
                    tz = -dz - tipc[2]
                    p = np.array([yaw0, pitch0, roll0, tx, ty, tz])
                    cands.append((_cost(p, pts3, dt, f, w, h, f * face_len_m / dz), p, dz))
            cands.sort(key=lambda c: c[0])
            prior = (tip, d0, pitch0, roll0, yaw0)
            for c0, p0, dz in cands[:6]:
                span = f * face_len_m / dz
                # a) burun dahil, geniş arama
                steps = np.diag([0.12, 0.08, 0.06, 0.01, 0.01, 0.05 * dz])     # ~7°, 5°, 3°, 1 cm, 1 cm, %5 uzaklık
                res = minimize(_cost, p0, args=(full3, dt, f, w, h, span, prior), method="Nelder-Mead",
                               options={"maxiter": 2000, "xatol": 1e-5, "fatol": 1e-7,
                                        "initial_simplex": np.vstack([p0, p0 + steps])})
                # b) burun hariç, küçük ince ayar
                p1 = res.x
                steps = np.diag([0.03, 0.02, 0.02, 0.002, 0.002, 0.01 * dz])
                res = minimize(_cost, p1, args=(pts3, dt, f, w, h, span, prior), method="Nelder-Mead",
                               options={"maxiter": 1000, "xatol": 1e-6, "fatol": 1e-8,
                                        "initial_simplex": np.vstack([p1, p1 + steps])})
                p = res.x
                dz_fin = -float((_rot(*p[:3]) @ tip)[2] + p[5])
                span_fin = f * face_len_m / max(dz_fin, 0.05)
                err = _cost(p, full3, dt, f, w, h, span_fin)          # kabul için: bütün profil, cezasız
                if _DEBUG:
                    print(f"  [profile] {a} yön {direction:+d} başlangıç {c0:.4f} → %{err * 100:.2f}, sapma {math.degrees(p[0]):.0f}°")
                if not YAW_OK[0] <= abs(math.degrees(p[0])) <= YAW_OK[1]:
                    continue
                if ref is not None and not DIST_OK[0] <= dz_fin / d0 <= DIST_OK[1]:
                    continue                                  # baş boyutu çaprazla tutarsız: yüz boyna/çeneye oturmuş
                # Profilde burun ucu ten çizgisinin en öne çıkan noktasıdır; modelin burun ucu oraya düşmüyorsa
                # yüz boyna/çeneye kilitlenmiştir (aynı uzaklıkta, yalnız aşağı kaymış eşleşme)
                tc = _rot(*p[:3]) @ tip + p[3:6]
                tuv = np.array([w / 2 + f * tc[0] / -tc[2], h / 2 - f * tc[1] / -tc[2]])
                ext = curve[np.argmin(curve[:, 0])] if direction < 0 else curve[np.argmax(curve[:, 0])]
                if np.linalg.norm(tuv - ext) > TIP_TOL_MM / 1000 * f / max(dz_fin, 0.05):
                    continue
                inside = _head_in_fg(p, head_tris, f, w, h, None if busy else mask)
                if inside < HEAD_IN_FG_MIN:
                    if _DEBUG:
                        print(f"  [profile] {a} {src_name}: kafa kişinin dışına taşıyor (%{inside * 100:.0f}), atlandı")
                    continue
                expected = direction == (-1 if EXPECTED_YAW[a] < 0 else 1)
                score = err if expected else err / SWAP_GAIN          # yüklenen alanın yönü öncelikli
                if best is None or score < best[4]:
                    best = (err, p, span_fin, direction, score, src_name, inside)
        if best is None:
            print(f"[profile] {a}: geçerli açıda kamera bulunamadı, profil kullanılmadı")
            continue
        err, p, span, direction, _, src_name, inside = best
        yaw_deg = math.degrees(p[0])
        ok = err <= PROFILE_MAX_ERR
        print(f"[profile] {a}: sapma {yaw_deg:.0f}°, eğim {math.degrees(p[1]):.0f}°, hata %{err * 100:.2f} yüz boyu, "
              f"çizgi: {src_name}, kafa kişi içinde %{inside * 100:.0f}" + ("" if ok else " → kullanılmadı"))
        if not ok:
            continue
        R = _rot(*p[:3])
        out[f"cam_{a}"] = np.concatenate([R, p[3:6, None]], 1).astype(np.float32)
        out[f"f_{a}"] = np.float32(f)
        out[f"span_{a}"] = np.float32(span)
        out[f"hw_{a}"] = np.array([h, w], np.float32)
        out[f"perr_{a}"] = np.float32(err * span)
        out[f"pyaw_{a}"] = np.float32(yaw_deg)
        # Hedef maske ten parçalarının birleşimiyle: en büyük parça boyunsa burun hedeften düşüyordu
        out[f"tmask_{a}"] = _target_mask(mask, sparts if sparts is not None else smask,
                                         f / max(-float((R @ tip)[2] + p[5]), 0.05), rgb, busy)
    return out
