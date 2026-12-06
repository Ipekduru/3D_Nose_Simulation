"""Uçtan uca akış: adımları sırayla çağırır, süre ölçer, yedek zinciri burada (tek yerde).

Yedek zinciri (Kişi 1 her durumda bir model alır):
  nose_vggt çökerse  → nose_contour çıktısı
  nose_contour çökerse → face_contour çıktısı
  face_contour çökerse → fit çıktısı
  çok görünümlü doku çökerse → yalnız ön fotoğraftan doku
  FLAME dosyası yoksa → placeholder (yalnız geliştirme için)
check / landmarks / fit çökerse model üretilemez → hata yükselir.
"""
from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from app import cache, config

STEPS = ["check", "landmarks", "focal", "fit", "face_contour", "profile", "nose_contour", "nose_vggt", "texture", "regions", "export"]


class PhotoError(Exception):
    """Fotoğraf uygunsuz. detail = /api/check biçimi (CONTRACT §5)."""

    def __init__(self, detail: dict):
        super().__init__("photo check failed")
        self.detail = detail


@dataclass
class Result:
    job_id: str
    mode: str  # full | safe | placeholder
    timings: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    fallbacks: list = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "job_id": self.job_id,
            "mode": self.mode,
            "glb_url": f"/api/files/{self.job_id}/model.glb",
            "regions_url": f"/api/files/{self.job_id}/regions.json",
            "cameras_url": f"/api/files/{self.job_id}/cameras.json",
            "timings": {k: round(v, 2) for k, v in self.timings.items()},
            "total_sec": round(sum(self.timings.values()), 2),
            "warnings": self.warnings,
            "fallbacks": self.fallbacks,
        }


_MODELS: dict = {}


def warmup() -> None:
    """Sunucu açılırken modelleri BİR KEZ belleğe yükle (hız bonusu için şart)."""
    from core import landmarks, nose_vggt
    from core.flame.model import Flame

    loaders = {"landmarker": landmarks.create_landmarker}
    if config.flame_ready():
        loaders["flame"] = lambda: Flame(config.FLAME_NPZ, device=config.DEVICE)
    if config.USE_VGGT:
        loaders["vggt"] = lambda: nose_vggt.load_model(config.VGGT_MODEL, config.DEVICE)
    for name, load in loaders.items():
        try:
            t = time.perf_counter()
            _MODELS[name] = load()
            print(f"[warmup] {name}: {time.perf_counter() - t:.1f} sn")
        except Exception as e:  # noqa: BLE001  (henüz yazılmamış modül sunucuyu düşürmesin)
            print(f"[warmup] {name} yüklenemedi: {type(e).__name__}: {e}")


def run(job_dir: Path, inputs: dict[str, Path], start_from: str | None = None) -> Result:
    job_dir.mkdir(parents=True, exist_ok=True)
    res = Result(job_id=job_dir.name, mode="full")

    if not config.flame_ready():
        from core import export
        t = time.perf_counter()
        export.placeholder(job_dir)
        res.timings["placeholder"] = time.perf_counter() - t
        res.mode = "placeholder"
        res.warnings.append("FLAME dosyası yok: geliştirme için örnek model gösteriliyor.")
        _write_timings(job_dir, res)
        return res

    skip = set(STEPS[: STEPS.index(start_from)]) if start_from else set()

    def step(name: str, fn, *args, **kwargs) -> dict:
        if name in skip:
            cached = cache.load(job_dir, name)
            if cached is not None:
                return cached
        t = time.perf_counter()
        out = fn(*args, **kwargs)
        res.timings[name] = time.perf_counter() - t
        cache.save(job_dir, name, out)
        return out

    def fallback(name: str, err: Exception) -> None:
        res.fallbacks.append(f"{name}: {type(err).__name__}: {err}")
        res.mode = "safe"
        traceback.print_exc()

    from core import (export, extra_cams, face_contour, fit, focal, landmarks, nose_contour, nose_vggt, photo_check,
                      profile, regions, texture)

    flame = _MODELS.get("flame")

    # 1) Fotoğraf kontrolü + yüz noktaları (çökerse model yok)
    chk = photo_check.check_all(inputs, _MODELS.get("landmarker"))
    if not chk["ok"]:
        raise PhotoError(chk)
    res.warnings += [m for p in chk["photos"].values() for m in p.get("messages", []) if p.get("ok")]
    lms = step("landmarks", landmarks.detect_all, inputs, _MODELS.get("landmarker"))
    # ±90° profiller yalnız burna katkı verir: MediaPipe tam profilde de bazen yüz "bulur" ama açıyı ~40° sanır;
    # o noktalar yüz şekline, odağa ve dokuya karışınca yüz genişliyor, şakağa kulak dokusu basılıyordu.
    # Üstten/alttan fotoğraflar da (extra_cams) yüz şekline girmez: yalnız doku ve karşılaştırma kamerası.
    all_lms = lms
    side_only = profile.PROFILE_VIEWS + extra_cams.EXTRA_VIEWS
    lms = {k: v for k, v in lms.items() if not k.startswith(tuple(f"{a}_" for a in side_only))}

    # 1b) Odak uzaklığı: EXIF yoksa (WhatsApp vb.) yüz çevresine en iyi oturan odak seçilir
    try:
        foc = step("focal", focal.choose, lms, inputs, flame)
        lms = focal.apply(lms, float(foc["f35"]))
        all_lms = focal.apply(all_lms, float(foc["f35"]))   # aynı telefon: üstten/alttan da bu odakla
        if not int(foc["exif"]):
            res.warnings.append(f"Fotoğraflarda kamera bilgisi (EXIF) yok: odak uzaklığı {float(foc['f35']):.0f} mm tahmin edildi.")
    except Exception as e:  # noqa: BLE001  (odak tahmini çökerse varsayılan odakla devam)
        traceback.print_exc()
        res.warnings.append(f"Odak tahmini çalışmadı ({type(e).__name__}): varsayılan odak kullanıldı.")

    # 2) Temel kafa (çökerse model yok)
    fitted = step("fit", fit.fit_multiview, lms, flame)
    verts = fitted["verts"]

    # 2b) Yüz çevresi (çene/yanak hattı fotoğraftaki kenara)
    try:
        verts = step("face_contour", face_contour.refine, fitted, lms, inputs, flame)["verts"]
    except Exception as e:  # noqa: BLE001
        fallback("face_contour", e)

    # 2c) ±90° profil kameraları (varsa; yoksa ya da bulunamazsa burun yalnız çaprazlarla)
    prof = {}
    if any(a in inputs for a in profile.PROFILE_VIEWS):
        try:
            prof = step("profile", profile.estimate, verts, flame.faces, fitted, inputs, lms, all_lms)
            missing = [a for a in profile.PROFILE_VIEWS if a in inputs and f"cam_{a}" not in prof]
            if missing:
                res.warnings.append(f"Profil fotoğrafı kullanılamadı ({', '.join(missing)}): burun çapraz fotoğraflardan.")
        except Exception as e:  # noqa: BLE001  (profil olmadan da model çıkar)
            traceback.print_exc()
            res.warnings.append(f"Profil adımı çalışmadı ({type(e).__name__}): burun çapraz fotoğraflardan.")
            prof = {}

    # 2d) Üstten / alttan kameraları (yüz modeli üzerinde, burundan önce: burun adımı da kullanır;
    #     bulunamazsa o fotoğraf yalnız kullanılmaz)
    fitted_tex, lms_tex, xc = fitted, lms, {}
    if any(a in inputs for a in extra_cams.EXTRA_VIEWS):
        try:
            xc = step("extra_cams", extra_cams.estimate, verts, flame.faces, all_lms)
            fitted_tex = {**fitted, **xc}
            lms_tex = {**lms, **{k: v for k, v in all_lms.items() if k.startswith(tuple(f"{a}_" for a in extra_cams.EXTRA_VIEWS))}}
            missing = [a for a in extra_cams.EXTRA_VIEWS if a in inputs and f"cam_{a}" not in xc]
            if missing:
                names = {"top": "üstten", "bottom": "alttan"}
                res.warnings.append(f"{', '.join(names[a] for a in missing).capitalize()} fotoğraf kullanılamadı (yüz/kamera bulunamadı).")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            res.warnings.append(f"Üstten/alttan fotoğraf adımı çalışmadı ({type(e).__name__}).")
            fitted_tex, lms_tex, xc = fitted, lms, {}

    # 3a) Burun konturu (ön %50, diğer görünümler eşit pay: nose_contour.VIEW_SHARE_FRONT)
    try:
        verts = step("nose_contour", nose_contour.refine, verts, fitted, lms_tex, inputs, profiles=prof,
                     extras=xc)["verts"]
    except Exception as e:  # noqa: BLE001
        fallback("nose_contour", e)

    # 3b) VGGT (isteğe bağlı)
    if config.USE_VGGT and "vggt" in _MODELS:
        try:
            verts = step("nose_vggt", nose_vggt.refine, verts, fitted, inputs, _MODELS["vggt"])["verts"]
        except Exception as e:  # noqa: BLE001
            fallback("nose_vggt", e)

    # 4) Doku
    try:
        tex = step("texture", texture.bake, verts, flame.faces, fitted_tex, inputs, lms_tex)
    except Exception as e:  # noqa: BLE001
        fallback("texture", e)
        tex = step("texture", texture.bake_front_only, verts, flame.faces, fitted, inputs)

    # 5) Bölgeler + GLB
    reg = regions.build(verts)
    t = time.perf_counter()
    export.write(job_dir, verts, flame.faces, tex, reg)
    res.timings["export"] = time.perf_counter() - t

    # 6) Fotoğraf açısı görünümü (kameralar + tarayıcıda açılan fotoğraf kopyaları); çökerse yalnız bu mod yok
    try:
        from core import photo_cams
        photo_cams.write(job_dir, inputs, fitted_tex, prof)
    except Exception:  # noqa: BLE001
        traceback.print_exc()

    _write_timings(job_dir, res)
    return res


def _write_timings(job_dir: Path, res: Result) -> None:
    (job_dir / "timings.json").write_text(json.dumps(res.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
