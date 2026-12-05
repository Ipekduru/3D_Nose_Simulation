"""Burun bölge maskeleri ve ağırlıkları (CONTRACT §6). Sahibi: C (A ile birlikte).

Bölgeler FLAME köşe indeksleriyle BİR KEZ tanımlanır (topoloji sabit). Ağırlık: bölge
merkezinden uzaklığa göre smoothstep, merkezde 1. export.py indeksleri GLB sırasına çevirir.
Dayanak noktaları (anchors) kişinin kendi mesh'inden hesaplanır.

Dönüş: {"anchors": {"tip": [x,y,z], ...},
        "regions": {"dorsum": (flame_indices: np.ndarray, weights: np.ndarray), ...}}
"""
from __future__ import annotations


def build(verts) -> dict:
    # TODO(C): FLAME burun köşe indeksleri (FLAME_masks.pkl "nose" + elle seçim) →
    #          dorsum, tip, alar_base, nose_all ... ; anchors: tip, subnasale, radix, dorsum_hump
    return {"anchors": {}, "regions": {}}
