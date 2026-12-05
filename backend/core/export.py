"""Adım 5: GLB + regions.json (CONTRACT §6). Sahibi: B.

Dikkat: UV dikişlerinde bir FLAME köşesi birden çok UV'ye sahip olur. GLB'de köşe
(flame_idx, uv_idx) çifti başına bir köşe olur, bu yüzden GLB köşe sırası FLAME'den farklıdır.
regions.json indeksleri burada GLB sırasına çevrilir. trimesh process=False şart.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh


def write(job_dir: Path, verts, faces, tex: dict, reg: dict) -> None:
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    vt, ft = np.asarray(tex["vt"]), np.asarray(tex["ft"], dtype=np.int64)

    # TODO(B): FLAME eksenleri CONTRACT §2'den farklıysa burada kanonik poza çevir.

    pairs = np.stack([faces.reshape(-1), ft.reshape(-1)], axis=1)
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    glb_faces = inv.reshape(-1, 3)
    glb_to_flame = uniq[:, 0]
    glb_verts, glb_uv = verts[glb_to_flame], vt[uniq[:, 1]]

    from PIL import Image

    image = Image.fromarray(np.asarray(tex["image"], dtype=np.uint8))
    image.save(job_dir / "texture.png")
    # Malzeme açıkça verilir: trimesh varsayılanı baseColorFactor 0.4 (doku %40 parlaklıkta, koyu görünür)
    # ve metallicFactor boş (glTF'te 1 = metal sayılır).
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image, baseColorFactor=[255, 255, 255, 255], metallicFactor=0.0, roughnessFactor=0.8
    )
    mesh = trimesh.Trimesh(
        glb_verts, glb_faces, visual=trimesh.visual.TextureVisuals(uv=glb_uv, material=material), process=False
    )
    mesh.export(job_dir / "model.glb", file_type="glb")

    _write_regions(job_dir, reg, glb_to_flame, len(verts))


def _write_regions(job_dir: Path, reg: dict, glb_to_flame: np.ndarray, n_flame: int) -> None:
    out = {"units": "m", "vertex_count": int(len(glb_to_flame)), "anchors": {}, "regions": {}}
    out["anchors"] = {k: [float(x) for x in v] for k, v in reg.get("anchors", {}).items()}
    for name, (idx, w) in reg.get("regions", {}).items():
        lut = np.zeros(n_flame)
        lut[np.asarray(idx, dtype=np.int64)] = w
        glb_w = lut[glb_to_flame]
        sel = np.nonzero(glb_w > 0)[0]
        out["regions"][name] = {"indices": sel.tolist(), "weights": np.round(glb_w[sel], 4).tolist()}
    (job_dir / "regions.json").write_text(json.dumps(out), encoding="utf-8")


def placeholder(job_dir: Path) -> None:
    """FLAME yokken arayüz geliştirmesi için: kafa boyutunda bir elipsoid + boş bölgeler."""
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    mesh.apply_scale([0.075, 0.11, 0.095])  # ~15 x 22 x 19 cm
    mesh.visual.vertex_colors = [224, 172, 140, 255]
    mesh.export(job_dir / "model.glb", file_type="glb")
    reg = {
        "units": "m",
        "vertex_count": int(len(mesh.vertices)),
        "anchors": {"tip": [0.0, 0.0, 0.095], "subnasale": [0.0, -0.02, 0.085], "radix": [0.0, 0.04, 0.085]},
        "regions": {},
    }
    (job_dir / "regions.json").write_text(json.dumps(reg), encoding="utf-8")
