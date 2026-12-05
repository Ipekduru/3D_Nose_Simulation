"""Adım 3b (isteğe bağlı, yalnız GPU): VGGT nokta bulutu ile burun ince ayarı. Sahibi: A.

Fotoğraflar (+ video varsa 10–20 kare → F13 video bonusu) → VGGT → nokta bulutu →
benzerlik dönüşümüyle FLAME'e hizala → yalnız burun bölgesini noktalara çek (non-rigid ICP).
İlk saatlerde test edilir; burun bulanıksa config.USE_VGGT=0.

Dönüş: {"verts": (5023, 3) m}
"""
from __future__ import annotations


def load_model(name: str, device: str):
    raise NotImplementedError("TODO(A): VGGT.from_pretrained(name).to(device).eval()")


def refine(verts, fitted: dict, inputs: dict, model) -> dict:
    raise NotImplementedError("TODO(A): VGGT ile burun")
