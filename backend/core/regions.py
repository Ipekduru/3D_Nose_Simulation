"""Burun bölge maskeleri ve ağırlıkları (CONTRACT §6). Sahibi: C (A ile birlikte).

Bölgeler FLAME köşe indeksleriyle BİR KEZ tanımlanır (topoloji sabit). Ağırlık: bölge
merkezinden uzaklığa göre smoothstep, merkezde 1. export.py indeksleri GLB sırasına çevirir.
Dayanak noktaları (anchors) kişinin kendi mesh'inden hesaplanır.

Dönüş: {"anchors": {"tip": [x,y,z], ...},
        "regions": {"dorsum": (flame_indices: np.ndarray, weights: np.ndarray), ...}}
"""
from __future__ import annotations


def build(verts) -> dict:
    # TODO(C): Burun bölgelerini ortalama kafadan GEOMETRİYLE kendimiz tanımla (burun ucuna uzaklık,
    #          öne çıkıklık, orta çizgiye uzaklık) → nose_all, dorsum, tip, alar_base ...;
    #          anchors: tip, subnasale, radix, dorsum_hump.
    #          FLAME_masks.pkl ticari değil: listeyi buraya kopyalama. Kullanılırsa README'de ❌.
    return {"anchors": {}, "regions": {}}
