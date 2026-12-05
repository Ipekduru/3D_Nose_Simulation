"""Burun bölge maskeleri ve ağırlıkları (CONTRACT §6). Sahibi: C.

Bölgeler FLAME şablonunda scripts/build_regions.py ile GEOMETRİYLE bir kez üretilir ve
core/nose_regions.json'a yazılır (ticari olmayan FLAME_masks.pkl kullanılmaz). Topoloji sabit
olduğu için indeksler ve ağırlıklar her kişide aynıdır; yalnız dayanak noktalarının konumu
kişinin kendi mesh'inden okunur. export.py indeksleri GLB sırasına çevirir.

Dönüş: {"anchors": {"tip": [x,y,z] (m), ...},
        "regions": {"dorsum": (flame_indices: np.ndarray, weights: np.ndarray), ...}}
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

REGIONS_JSON = Path(__file__).with_name("nose_regions.json")


def smoothstep(e0, e1, x):
    """0 → 1 yumuşak geçiş; e0 > e1 de olabilir (ters yön)."""
    t = np.clip((np.asarray(x, dtype=float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@lru_cache(maxsize=1)
def _load() -> dict:
    return json.loads(REGIONS_JSON.read_text(encoding="utf-8"))


def build(verts, data: dict | None = None) -> dict:
    data = data or _load()
    verts = np.asarray(verts)
    return {
        "anchors": {k: verts[i] for k, i in data["anchors"].items()},
        "regions": {k: (np.asarray(r["indices"], dtype=np.int64), np.asarray(r["weights"], dtype=float))
                    for k, r in data["regions"].items()},
    }
