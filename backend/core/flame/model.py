"""FLAME ileri geçişi, chumpy'siz (kendi kodumuz). Sahibi: A.

Girdi: assets/flame/flame2023_open.npz (scripts/convert_flame.py çıktısı).
Nötr pozda (jaw/neck/eyes = 0) LBS kimliktir; global dönüş kameraya bırakılır:
    v = v_template + shapedirs[..., :n_shape] @ betas + shapedirs[..., n_shape:] @ expr
Gerekirse çene pozu için posedirs + LBS sonradan eklenir.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

N_SHAPE_TOTAL = 300   # FLAME 2023 Open: 300 shape + 100 expression


class Flame:
    def __init__(self, npz_path: Path, device: str = "cuda", n_shape: int = 300, n_expr: int = 100):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        d = np.load(npz_path)
        self.faces: np.ndarray = d["f"].astype(np.int64)  # (F, 3), export ve doku kullanır
        self.n_verts: int = d["v_template"].shape[0]      # 5023
        self.n_shape, self.n_expr = n_shape, n_expr

        sd = d["shapedirs"].astype(np.float32)
        self.v_template = torch.from_numpy(d["v_template"].astype(np.float32)).to(self.device)
        self.shapedirs = torch.from_numpy(sd[:, :, :n_shape].copy()).to(self.device)
        self.exprdirs = torch.from_numpy(sd[:, :, N_SHAPE_TOTAL:N_SHAPE_TOTAL + n_expr].copy()).to(self.device)
        self.faces_t = torch.from_numpy(self.faces).to(self.device)

    def vertices(self, betas, expr=None, idx=None):
        """(n,) betas [+ (m,) expr] torch → (V, 3) torch, metre.

        betas/expr modeldekinden kısa olabilir (ilk n bileşen kullanılır).
        idx verilirse yalnız o köşeler hesaplanır (oturtmada hız için).
        """
        vt, sd, ed = self.v_template, self.shapedirs, self.exprdirs
        if idx is not None:
            vt, sd, ed = vt[idx], sd[idx], ed[idx]
        v = vt + sd[..., : betas.shape[-1]] @ betas
        if expr is not None:
            v = v + ed[..., : expr.shape[-1]] @ expr
        return v
