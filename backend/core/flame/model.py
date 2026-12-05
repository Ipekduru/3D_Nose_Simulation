"""FLAME ileri geçişi, chumpy'siz (kendi kodumuz). Sahibi: A.

Girdi: assets/flame/flame2023_open.npz (scripts/convert_flame.py çıktısı).
Nötr pozda (jaw/neck/eyes = 0) LBS kimliktir; global dönüş kameraya bırakılır:
    v = v_template + shapedirs[..., :n_shape] @ betas + shapedirs[..., n_shape:] @ expr
Gerekirse çene pozu için posedirs + LBS sonradan eklenir.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class Flame:
    def __init__(self, npz_path: Path, device: str = "cuda", n_shape: int = 300):
        d = np.load(npz_path)
        self.faces: np.ndarray = d["f"].astype(np.int64)  # (F, 3), export ve doku kullanır
        self.n_verts: int = d["v_template"].shape[0]      # 5023
        # TODO(A): v_template, shapedirs → torch tensör (device; cuda yoksa cpu)
        raise NotImplementedError("TODO(A): FLAME ileri geçişi")

    def vertices(self, betas, expr=None):
        """(n_shape,) [+ (n_expr,)] torch → (5023, 3) torch, metre."""
        raise NotImplementedError
